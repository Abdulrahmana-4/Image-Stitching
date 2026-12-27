"""Multi-image panorama stitching built on OpenCV's ``cv2.detail`` module.

Two scene models:

* ``panorama``: photos from a camera rotating about one point (projected onto a sphere etc.)
* ``scans``: flat subjects photographed or scanned piece by piece (maps, documents),
  related by shift + rotation + scale; ``auto`` (the default) detects this case.

Pipeline (each stage runs at the resolution it needs):

    work scale     features -> pairwise matching -> keep connected images
                   -> camera estimation (K, R) -> bundle adjustment -> wave correction
    seam scale     warp -> exposure compensation -> graph-cut seams
    compose scale  warp -> apply exposure gains + seams -> multi-band blending
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from .io import megapix_scale
from .matching import Matcher, RawMatches, SiftMatcher, build_pairwise, match_features

log = logging.getLogger(__name__)

WARP_TYPES = ("spherical", "cylindrical", "plane", "fisheye", "stereographic", "mercator")
MODES = ("auto", "panorama", "scans")
CROPS = ("rect", "bbox", "none")

# "auto" picks scans when a flat model keeps this share of the matches a perspective model keeps.
# Measured on the benchmark: rotating cameras 0.22-0.59, scans and crops 0.92-1.0.
FLAT_INLIER_RATIO = 0.85
# A pair whose matches land further than this (px, work scale) from where the cameras put them
# is a false match (e.g. a repeating window grid) and gets dropped.
PAIR_ERROR_PX = 4.0
MAX_DROPPED_PAIRS = 10
# Total size of the warped images used for exposure and seam finding.
MAX_SEAM_PIXELS = 2.5e6
# A panorama this many times larger than all inputs together means camera estimation failed.
MAX_CANVAS_RATIO = 25.0


class StitchError(RuntimeError):
    """The images could not be stitched (no overlap, failed camera estimation, ...)."""


@dataclass
class StitchConfig:
    work_megapix: float = 0.6
    """Resolution for feature matching and camera estimation."""
    seam_megapix: float = 0.1
    """Resolution for exposure compensation and seam finding (the slow, low-detail steps)."""
    compose_megapix: float = -1.0
    """Resolution of the output; ``<= 0`` uses the full input resolution."""
    conf_thresh: float = 1.0
    """Minimum pair confidence for two images to count as overlapping."""
    ransac_thresh: float = 3.0
    """Max reprojection error (px, at work scale) for a match to be a homography inlier."""
    mode: str = "auto"
    """``panorama`` (rotating camera), ``scans`` (flat subject) or ``auto``."""
    warp: str = "spherical"
    """Projection surface in panorama mode (scans always use an affine warp)."""
    wave_correction: bool = True
    """Straighten the horizon (horizontal or vertical panorama, picked from the camera layout)."""
    blend_strength: float = 5.0
    """Width of the multi-band blend as a percentage of the panorama size."""
    crop: str = "rect"
    """``rect``: largest rectangle with no empty pixels, ``bbox``: bounding box of the content, ``none``."""

    def __post_init__(self) -> None:
        if self.warp not in WARP_TYPES:
            raise ValueError(f"unknown warp {self.warp!r}; choose from {WARP_TYPES}")
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}; choose from {MODES}")
        if self.crop not in CROPS:
            raise ValueError(f"unknown crop {self.crop!r}; choose from {CROPS}")


class ExposureCompensator:
    """Colour gains per image, then brightness gains per 32x32 block.

    OpenCV's block compensator only fixes brightness, so white-balance differences
    stay visible. Per-channel gains fix the colour first, then the blocks even out
    brightness that changes inside a photo (vignetting, sun on one side).
    """

    def __init__(self, iterations: int = 5, block: int = 32) -> None:
        self._colour = cv2.detail_ChannelsCompensator(iterations)
        self._blocks = cv2.detail_BlocksGainCompensator(block, block, 1)

    def feed(self, corners: list, images: list[np.ndarray], masks: list[np.ndarray]) -> None:
        self._colour.feed(corners=corners, images=images, masks=masks)
        fixed = [self._colour.apply(i, c, im, m) for i, (c, im, m) in enumerate(zip(corners, images, masks,
                                                                                    strict=True))]
        self._blocks.feed(corners=corners, images=fixed, masks=masks)

    def apply(self, index: int, corner: tuple[int, int], image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return self._blocks.apply(index, corner, self._colour.apply(index, corner, image, mask), mask)


@dataclass
class StitchResult:
    panorama: np.ndarray
    indices: list[int]
    """Indices (into the input list) of the images that made it into the panorama."""
    cameras: list = field(repr=False, default_factory=list)
    mode: str = "panorama"
    """The scene model actually used (``panorama`` or ``scans``)."""


def _scaled_K(camera: cv2.detail.CameraParams, factor: float) -> np.ndarray:
    """Intrinsics for an image resized by ``factor`` (focal length and principal point scale)."""
    K = camera.K().astype(np.float32)
    K[:2] *= factor
    return K


def _select_component(features, pairwise, conf_thresh):
    """Keep the largest group of mutually overlapping images; re-index features and matches."""
    n = len(features)
    keep = [int(i) for i in np.asarray(cv2.detail.leaveBiggestComponent(features, pairwise, conf_thresh)).ravel()]
    if len(keep) < 2:
        raise StitchError("no two images overlap enough to stitch (try lowering conf_thresh)")
    new_index = {old: new for new, old in enumerate(keep)}
    sub_features = [features[i] for i in keep]
    for new, f in enumerate(sub_features):
        f.img_idx = new
    sub_pairwise = []
    for a in keep:
        for b in keep:
            info = pairwise[a * n + b]
            if a != b:
                info.src_img_idx, info.dst_img_idx = new_index[a], new_index[b]
            sub_pairwise.append(info)
    return keep, sub_features, sub_pairwise


def flatness(raw: RawMatches, cfg: StitchConfig) -> float:
    """How well a flat model explains the matches, compared with a perspective model.

    For every overlapping pair, both a homography (perspective) and a similarity
    transform (shift, rotation, scale) are fitted, and the matches each one
    explains within ``ransac_thresh`` pixels are counted. Returns the median
    ratio similarity/homography: about 1.0 for scans and crops, clearly lower
    for a rotating camera, whose views differ by perspective.
    """
    ratios = []
    for (i, j), pairs in raw.pairs.items():
        if len(pairs) < 20:
            continue
        src = raw.features[i].keypoints[pairs[:, 0]].astype(np.float64)
        dst = raw.features[j].keypoints[pairs[:, 1]].astype(np.float64)
        H, _ = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, cfg.ransac_thresh)
        A, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=cfg.ransac_thresh)
        if H is None or A is None:
            continue
        n_persp = (np.linalg.norm(cv2.perspectiveTransform(src[None], H)[0] - dst, axis=1) < cfg.ransac_thresh).sum()
        n_flat = (np.linalg.norm(src @ A[:, :2].T + A[:, 2] - dst, axis=1) < cfg.ransac_thresh).sum()
        if n_persp / (8 + 0.3 * len(pairs)) > cfg.conf_thresh:  # only pairs that really overlap
            ratios.append(n_flat / n_persp)
    return float(np.median(ratios)) if ratios else 0.0


def _estimate(features, pairwise, mode: str, cfg: StitchConfig) -> list:
    """Initial cameras from the pairwise models, refined by bundle adjustment."""
    if mode == "scans":
        estimator, adjuster = cv2.detail_AffineBasedEstimator(), cv2.detail_BundleAdjusterAffinePartial()
    else:
        estimator, adjuster = cv2.detail_HomographyBasedEstimator(), cv2.detail_BundleAdjusterRay()
    ok, cameras = estimator.apply(features, pairwise, None)
    if not ok:
        raise StitchError("camera estimation failed")
    for cam in cameras:
        cam.R = cam.R.astype(np.float32)
    adjuster.setConfThresh(cfg.conf_thresh)
    ok, cameras = adjuster.apply(features, pairwise, cameras)
    if not ok:
        raise StitchError("bundle adjustment failed")
    return cameras


def _pair_errors(pairwise, keypoints: list[np.ndarray], cameras: list, cfg: StitchConfig) -> dict:
    """Median distance (px) between each pair's matches and where the estimated cameras put them.

    For rotating cameras the cameras predict every pairwise homography as
    ``K_j R_j^T R_i K_i^-1``. A pair whose matches disagree with that prediction
    was matched wrongly, e.g. on a repeating pattern such as a window grid.
    """
    n = len(cameras)
    K = [c.K().astype(np.float64) for c in cameras]
    R = [c.R.astype(np.float64) for c in cameras]
    errors = {}
    for i in range(n):
        for j in range(i + 1, n):
            info = pairwise[i * n + j]
            if info.confidence <= cfg.conf_thresh:
                continue
            idx = np.array([(m.queryIdx, m.trainIdx) for m in info.matches])
            idx = idx[np.asarray(info.inliers_mask).ravel().astype(bool)]
            src, dst = keypoints[i][idx[:, 0]].astype(np.float64), keypoints[j][idx[:, 1]].astype(np.float64)
            H = K[j] @ R[j].T @ R[i] @ np.linalg.inv(K[i])
            errors[(i, j)] = float(np.median(np.linalg.norm(cv2.perspectiveTransform(src[None], H)[0] - dst, axis=1)))
    return errors


def _register(work_imgs: list[np.ndarray], raw: RawMatches, mode: str, cfg: StitchConfig):
    """Fit pairwise models, keep the connected images and estimate one camera per image.

    In panorama mode, pairs that contradict the jointly estimated cameras are
    dropped one at a time (worst first) and the cameras re-estimated, so a few
    wrong matches can't bend the whole panorama.
    """
    model = "affine" if mode == "scans" else "homography"
    all_features, all_pairwise = build_pairwise(work_imgs, raw, model, cfg.ransac_thresh)
    n_all = len(work_imgs)

    for _ in range(MAX_DROPPED_PAIRS + 1):
        keep, features, pairwise = _select_component(all_features, all_pairwise, cfg.conf_thresh)
        cameras = _estimate(features, pairwise, mode, cfg)
        if mode != "panorama":
            break
        errors = _pair_errors(pairwise, [raw.features[k].keypoints for k in keep], cameras, cfg)
        if not errors:
            break
        (i, j), worst = max(errors.items(), key=lambda kv: kv[1])
        if worst <= max(PAIR_ERROR_PX, 5 * float(np.median(list(errors.values())))):
            break
        a, b = keep[i], keep[j]
        log.info("dropping image pair (%d, %d): its matches are %.1f px off the joint solution", a, b, worst)
        all_pairwise[a * n_all + b].confidence = 0.0
        all_pairwise[b * n_all + a].confidence = 0.0

    if mode == "panorama" and cfg.wave_correction:
        rmats = cv2.detail.waveCorrect([np.copy(c.R) for c in cameras], cv2.detail.WAVE_CORRECT_AUTO)
        for cam, R in zip(cameras, rmats, strict=True):
            cam.R = R
    return keep, cameras


def largest_rectangle(mask: np.ndarray, max_side: int = 800) -> tuple[int, int, int, int]:
    """Largest axis-aligned rectangle ``(x, y, w, h)`` that lies entirely inside the mask.

    Row by row, each column's height counts how many filled pixels stack up above it,
    and the biggest rectangle under that histogram is found with a stack. The search
    runs on a copy shrunk to ``max_side`` pixels, then the rectangle is scaled back.
    """
    scale = min(1.0, max_side / max(mask.shape))
    small = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) >= 255
    rows, cols = small.shape
    heights = np.zeros(cols + 1, dtype=int)  # one extra 0 column empties the stack at the end
    best = (0, 0, 0, 0, 0)  # area, x, y, w, h
    for y in range(rows):
        heights[:cols] = np.where(small[y], heights[:cols] + 1, 0)
        stack = []  # (start column, height), heights increasing
        for x in range(cols + 1):
            start = x
            while stack and stack[-1][1] >= heights[x]:
                start, h = stack.pop()
                if h * (x - start) > best[0]:
                    best = (h * (x - start), start, y - h + 1, x - start, h)
            stack.append((start, heights[x]))
    _, x, y, w, h = best
    # Scale back, shrinking by one small pixel on each side so no empty border creeps in.
    x0, y0 = int(np.ceil((x + 1) / scale)), int(np.ceil((y + 1) / scale))
    x1, y1 = int((x + w - 1) / scale), int((y + h - 1) / scale)
    return x0, y0, max(x1 - x0, 1), max(y1 - y0, 1)


def _check_canvas(rois: list, input_area: float, mode: str) -> tuple[int, int, int, int]:
    """Union of the warped image rectangles; fail early if it is absurdly large."""
    dst_roi = cv2.detail.resultRoi(corners=[r[:2] for r in rois], sizes=[r[2:] for r in rois])
    ratio = dst_roi[2] * dst_roi[3] / input_area
    if not np.isfinite(ratio) or ratio > MAX_CANVAS_RATIO:
        hint = "try mode='scans' for flat subjects" if mode == "panorama" else "check that the images overlap"
        raise StitchError(f"the panorama would be {dst_roi[2]} x {dst_roi[3]} px ({ratio:.0f}x the inputs): "
                          f"camera estimation failed; {hint}")
    return dst_roi


def stitch(
    images: list[np.ndarray],
    matcher: Matcher | None = None,
    config: StitchConfig | None = None,
) -> StitchResult:
    """Stitch overlapping BGR images taken from (roughly) one viewpoint into a panorama.

    Images that don't overlap the largest connected group are left out; see
    ``StitchResult.indices``. Images are assumed to share one resolution.
    """
    cfg = config or StitchConfig()
    matcher = matcher or SiftMatcher()
    if len(images) < 2:
        raise StitchError("need at least two images")

    full_shape = images[0].shape
    work_scale = megapix_scale(full_shape, cfg.work_megapix)
    seam_scale = megapix_scale(full_shape, cfg.seam_megapix)
    compose_scale = megapix_scale(full_shape, cfg.compose_megapix)

    # --- registration (work scale) -----------------------------------------
    work_imgs = [cv2.resize(im, None, fx=work_scale, fy=work_scale, interpolation=cv2.INTER_AREA)
                 if work_scale < 1 else im for im in images]
    raw = match_features(work_imgs, matcher)
    mode = cfg.mode
    if mode == "auto":
        flat = flatness(raw, cfg)
        mode = "scans" if flat >= FLAT_INLIER_RATIO else "panorama"
        log.info("flat model keeps %.0f%% of the matches: %s mode", 100 * flat, mode)
    keep, cameras = _register(work_imgs, raw, mode, cfg)
    if len(keep) < len(images):
        log.warning("left out %d image(s) that don't overlap the rest: %s",
                    len(images) - len(keep), sorted(set(range(len(images))) - set(keep)))
    images = [images[i] for i in keep]
    focal = float(np.median([c.focal for c in cameras]))
    warp_type = "affine" if mode == "scans" else cfg.warp
    log.info("registered %d images (%s mode), median focal %.0f px (work scale)", len(images), mode, focal)

    # --- exposure + seams (seam scale) -------------------------------------
    def seam_layout(scale: float):
        aspect = scale / work_scale
        warper = cv2.PyRotationWarper(warp_type, focal * aspect)
        sizes = [(int(round(im.shape[1] * scale)), int(round(im.shape[0] * scale))) for im in images]
        rois = [warper.warpRoi(sz, _scaled_K(cam, aspect), cam.R) for sz, cam in zip(sizes, cameras, strict=True)]
        return warper, aspect, sizes, rois

    warper, seam_aspect, seam_sizes, seam_rois = seam_layout(seam_scale)
    _check_canvas(seam_rois, sum(w * h for w, h in seam_sizes), mode)
    # Photos aimed near straight up or down get stretched wide on the sphere, and the graph cut
    # slows down badly with size, so shrink the seam images until they fit the budget.
    warped_area = sum(r[2] * r[3] for r in seam_rois)
    if warped_area > MAX_SEAM_PIXELS:
        seam_scale *= np.sqrt(MAX_SEAM_PIXELS / warped_area)
        warper, seam_aspect, seam_sizes, seam_rois = seam_layout(seam_scale)
    corners, warped, masks = [], [], []
    for img, cam in zip(images, cameras, strict=True):
        small = cv2.resize(img, None, fx=seam_scale, fy=seam_scale, interpolation=cv2.INTER_AREA)
        K = _scaled_K(cam, seam_aspect)
        corner, img_wp = warper.warp(small, K, cam.R, cv2.INTER_LINEAR, cv2.BORDER_REFLECT)
        full = np.full(small.shape[:2], 255, np.uint8)
        _, mask_wp = warper.warp(full, K, cam.R, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
        corners.append(corner)
        warped.append(img_wp)
        masks.append(mask_wp)

    compensator = ExposureCompensator()
    compensator.feed(corners, warped, masks)

    seam_finder = cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD")
    seam_masks = seam_finder.find([w.astype(np.float32) for w in warped], corners, [cv2.UMat(m) for m in masks])
    seam_masks = [m.get() for m in seam_masks]
    del warped, masks

    # --- composition (compose scale) ---------------------------------------
    compose_aspect = compose_scale / work_scale
    warper = cv2.PyRotationWarper(warp_type, focal * compose_aspect)
    sizes = [(int(round(im.shape[1] * compose_scale)), int(round(im.shape[0] * compose_scale))) for im in images]
    rois = [warper.warpRoi(sz, _scaled_K(cam, compose_aspect), cam.R) for sz, cam in zip(sizes, cameras, strict=True)]
    dst_roi = _check_canvas(rois, sum(w * h for w, h in sizes), mode)

    blender = cv2.detail_MultiBandBlender()
    blend_width = np.sqrt(dst_roi[2] * dst_roi[3]) * cfg.blend_strength / 100
    blender.setNumBands(max(1, int(np.ceil(np.log2(max(blend_width, 2)))) - 1))
    blender.prepare(dst_roi)

    for i, (img, cam, size) in enumerate(zip(images, cameras, sizes, strict=True)):
        if compose_scale < 1:
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        K = _scaled_K(cam, compose_aspect)
        corner, img_wp = warper.warp(img, K, cam.R, cv2.INTER_LINEAR, cv2.BORDER_REFLECT)
        full = np.full(img.shape[:2], 255, np.uint8)
        _, mask_wp = warper.warp(full, K, cam.R, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
        img_wp = compensator.apply(i, corner, img_wp, mask_wp)
        # Seams were found at low resolution: upscale them and stay inside this image's mask.
        seam = cv2.dilate(seam_masks[i], None)
        seam = cv2.resize(seam, (mask_wp.shape[1], mask_wp.shape[0]), interpolation=cv2.INTER_LINEAR_EXACT)
        blender.feed(img_wp.astype(np.int16), cv2.bitwise_and(seam, mask_wp), corner)

    result, result_mask = blender.blend(None, None)
    pano = cv2.convertScaleAbs(result)
    if cfg.crop != "none":
        x, y, w, h = largest_rectangle(result_mask) if cfg.crop == "rect" else cv2.boundingRect(result_mask)
        pano = pano[y:y + h, x:x + w]
    log.info("panorama %d x %d", pano.shape[1], pano.shape[0])
    return StitchResult(panorama=pano, indices=keep, cameras=cameras, mode=mode)
