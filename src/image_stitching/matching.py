"""Feature detection and matching.

A matcher has two methods: ``detect(image)`` once per image and
``match(features_a, features_b)`` once per image pair, returning index pairs.
``build_pairwise`` turns the matches into the ``cv2.detail`` objects the
OpenCV pipeline expects, so any matcher can be plugged in.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)

MIN_MATCHES = 6  # same minimum as cv2.detail.BestOf2NearestMatcher


@dataclass
class Features:
    """Keypoints of one image plus whatever the matcher needs to compare them."""

    keypoints: np.ndarray  # (N, 2) float32, (x, y) pixel coordinates
    descriptors: Any = None


class Matcher(Protocol):
    def detect(self, image: np.ndarray) -> Features: ...

    def match(self, a: Features, b: Features) -> np.ndarray: ...


class SiftMatcher:
    """SIFT keypoints, FLANN nearest neighbours and Lowe's ratio test."""

    def __init__(self, ratio: float = 0.75) -> None:
        self.ratio = ratio
        self._sift = cv2.SIFT_create()
        self._flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64})
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def detect(self, image: np.ndarray) -> Features:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        # SIFT drops low-contrast keypoints, so in a dark photo most real detail is lost.
        # Evening out local contrast fixes that; the blur first keeps noise from becoming keypoints.
        gray = self._clahe.apply(cv2.GaussianBlur(gray, (0, 0), 1.0))
        kps, des = self._sift.detectAndCompute(gray, None)
        pts = np.array([kp.pt for kp in kps], dtype=np.float32).reshape(-1, 2)
        return Features(pts, des)

    def match(self, a: Features, b: Features) -> np.ndarray:
        if a.descriptors is None or b.descriptors is None or len(a.descriptors) < 2 or len(b.descriptors) < 2:
            return np.empty((0, 2), dtype=int)
        knn = self._flann.knnMatch(a.descriptors, b.descriptors, k=2)
        pairs = [
            (best.queryIdx, best.trainIdx)
            for best, second in (p for p in knn if len(p) == 2)
            if best.distance < self.ratio * second.distance
        ]
        return np.array(pairs, dtype=int).reshape(-1, 2)


class LightGlueMatcher:
    """ALIKED keypoints matched with LightGlue (experimental, needs ``pip install -e .[lightglue]``)."""

    def __init__(self, max_keypoints: int = 2048, device: str | None = None) -> None:
        try:
            import torch
            from lightglue import ALIKED, LightGlue
        except ImportError as e:
            raise ImportError(
                "LightGlue matching needs PyTorch and LightGlue: pip install -e .[lightglue]"
            ) from e
        self._torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._extractor = ALIKED(max_num_keypoints=max_keypoints).eval().to(self.device)
        self._matcher = LightGlue(features="aliked").eval().to(self.device)

    def detect(self, image: np.ndarray) -> Features:
        from lightglue.utils import numpy_image_to_torch

        tensor = numpy_image_to_torch(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).to(self.device)
        with self._torch.inference_mode():
            feats = self._extractor.extract(tensor, resize=None)
        pts = feats["keypoints"][0].cpu().numpy().astype(np.float32)
        return Features(pts, feats)

    def match(self, a: Features, b: Features) -> np.ndarray:
        with self._torch.inference_mode():
            out = self._matcher({"image0": a.descriptors, "image1": b.descriptors})
        return out["matches"][0].cpu().numpy().astype(int).reshape(-1, 2)


MATCHERS: dict[str, type] = {"sift": SiftMatcher, "lightglue": LightGlueMatcher}


def create_matcher(name: str, **kwargs: Any) -> Matcher:
    try:
        return MATCHERS[name](**kwargs)
    except KeyError:
        raise ValueError(f"unknown matcher {name!r}; choose from {sorted(MATCHERS)}") from None


_BLANK = np.zeros((8, 8), np.uint8)
_ORB = cv2.ORB_create()


def _to_image_features(idx: int, image: np.ndarray, feats: Features) -> cv2.detail.ImageFeatures:
    # A bare cv2.detail.ImageFeatures() has an uninitialized descriptor matrix that
    # crashes the Python bindings, so get a valid (empty) object from OpenCV and fill it.
    f = cv2.detail.computeImageFeatures2(_ORB, _BLANK)
    f.img_idx = idx
    f.img_size = (image.shape[1], image.shape[0])
    f.keypoints = [cv2.KeyPoint(float(x), float(y), 1.0) for x, y in feats.keypoints]
    return f


def _matches_info(src: int, dst: int, pairs: np.ndarray, H: np.ndarray, inliers: np.ndarray) -> cv2.detail.MatchesInfo:
    info = cv2.detail.MatchesInfo()
    info.src_img_idx, info.dst_img_idx = src, dst
    info.matches = [cv2.DMatch(int(q), int(t), 0.0) for q, t in pairs]
    info.inliers_mask = inliers.astype(np.uint8)
    info.num_inliers = int(inliers.sum())
    info.H = H
    # Brown & Lowe (2007) confidence: above 1 means the images really overlap. OpenCV also
    # zeroes pairs above 3 as duplicates, but with this ratio test + MAGSAC good pairs reach 3.
    info.confidence = info.num_inliers / (8 + 0.3 * len(pairs))
    return info


def _is_plausible(H: np.ndarray) -> bool:
    """Reject degenerate transforms (e.g. fit to random matches between unrelated images).

    Neither a camera rotation nor a scan flips or collapses the image, so the
    local area scale ``det(H[:2, :2])`` must be positive and not extreme.
    """
    det = np.linalg.det(H[:2, :2] / H[2, 2]) if abs(H[2, 2]) > 1e-12 else 0.0
    return 1e-3 < det < 1e3


@dataclass
class RawMatches:
    """Features of every image and the matched index pairs of every image pair (i < j)."""

    features: list[Features]
    pairs: dict[tuple[int, int], np.ndarray]


def match_features(images: list[np.ndarray], matcher: Matcher) -> RawMatches:
    """Detect features once per image and match every pair (the slow part)."""
    feats = [matcher.detect(img) for img in images]
    for i, f in enumerate(feats):
        log.debug("image %d: %d keypoints", i, len(f.keypoints))
    n = len(images)
    pairs = {(i, j): matcher.match(feats[i], feats[j]) for i in range(n) for j in range(i + 1, n)}
    return RawMatches(feats, pairs)


def _fit(src: np.ndarray, dst: np.ndarray, model: str, thresh: float) -> tuple[np.ndarray | None, np.ndarray | None]:
    if model == "homography":
        H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, thresh)
    else:  # affine: shift + rotation + uniform scale, for flat scans
        M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=thresh)
        H = np.vstack([M, [0.0, 0.0, 1.0]]) if M is not None else None
    if H is None or mask is None or not _is_plausible(H):
        return None, None
    return H, mask.ravel().astype(bool)


def build_pairwise(
    images: list[np.ndarray],
    raw: RawMatches,
    model: str = "homography",
    ransac_thresh: float = 3.0,
) -> tuple[list[cv2.detail.ImageFeatures], list[cv2.detail.MatchesInfo]]:
    """Fit a geometric model to every matched pair, in ``cv2.detail`` format.

    ``pairwise[i * n + j]`` describes image pair ``(i, j)``; its ``H`` maps i -> j.
    """
    n = len(images)
    feats = raw.features
    pairwise = [cv2.detail.MatchesInfo() for _ in range(n * n)]
    for (i, j), pairs in raw.pairs.items():
        H, inliers = None, None
        if len(pairs) >= MIN_MATCHES:
            H, inliers = _fit(feats[i].keypoints[pairs[:, 0]], feats[j].keypoints[pairs[:, 1]], model, ransac_thresh)
        if H is None:
            for a, b in ((i, j), (j, i)):
                pairwise[a * n + b].src_img_idx, pairwise[a * n + b].dst_img_idx = a, b
            continue
        pairwise[i * n + j] = _matches_info(i, j, pairs, H, inliers)
        pairwise[j * n + i] = _matches_info(j, i, pairs[:, ::-1], np.linalg.inv(H), inliers)
        log.debug("pair (%d, %d): %d matches, %d inliers, confidence %.2f",
                  i, j, len(pairs), inliers.sum(), pairwise[i * n + j].confidence)

    features = [_to_image_features(i, img, f) for i, (img, f) in enumerate(zip(images, feats, strict=True))]
    return features, pairwise

