"""Exposure compensation, seam finding and blending, from scratch.

References for ``cv2.detail`` ExposureCompensator / SeamFinder / Blender.
"""

from __future__ import annotations

import cv2
import numpy as np


def _distance_to_border(mask: np.ndarray) -> np.ndarray:
    """Distance of every mask pixel to the nearest pixel outside it (the canvas edge counts as outside)."""
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


def feather_blend(img_a: np.ndarray, mask_a: np.ndarray, img_b: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """Weighted average where each image's weight is its distance to its own border.

    Hides brightness steps well, but ghosts any misaligned content because it
    averages across the whole overlap.
    """
    w_a, w_b = _distance_to_border(mask_a), _distance_to_border(mask_b)
    total = w_a + w_b
    total[total == 0] = 1
    out = (img_a * w_a[..., None] + img_b * w_b[..., None]) / total[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def overlap_gain(img_a: np.ndarray, mask_a: np.ndarray, img_b: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """Per-channel brightness ratio A / B over the overlap (1.0 = equal exposure)."""
    overlap = mask_a & mask_b
    if not overlap.any():
        raise ValueError("images do not overlap")
    mean_b = img_b[overlap].mean(axis=0)
    return img_a[overlap].mean(axis=0) / np.maximum(mean_b, 1e-6)


def gain_compensate(img_b: np.ndarray, mask_b: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Scale image B by ``gain``; exposure is a global camera setting, so one factor fixes the whole image."""
    out = img_b * gain
    out[~mask_b] = 0
    return np.clip(out, 0, 255)


def overlap_difference(img_a: np.ndarray, img_b: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    """Absolute gray-level difference inside the overlap (0 elsewhere): high = misaligned/ghosting."""
    gray_a = cv2.cvtColor(np.clip(img_a, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64)
    gray_b = cv2.cvtColor(np.clip(img_b, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64)
    return np.abs(gray_a - gray_b) * overlap


def find_vertical_seam(diff: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    """Cheapest top-to-bottom path through the overlap (dynamic programming).

    ``cost`` is the image difference inside the overlap and very large outside,
    so the seam passes where both images agree. Returns ``seam[row] = column``.
    """
    cost = np.where(overlap, diff, 1e6)
    rows, cols = cost.shape
    acc = cost.astype(np.float64).copy()
    back = np.zeros((rows, cols), dtype=np.int8)
    col_idx = np.arange(cols)
    for r in range(1, rows):
        prev = acc[r - 1]
        choices = np.stack([np.r_[np.inf, prev[:-1]], prev, np.r_[prev[1:], np.inf]])
        best = choices.argmin(axis=0)
        acc[r] += choices[best, col_idx]
        back[r] = best - 1

    seam = np.zeros(rows, dtype=int)
    seam[-1] = int(acc[-1].argmin())
    for r in range(rows - 1, 0, -1):
        seam[r - 1] = seam[r] + back[r, seam[r]]
    return seam


def seam_blend(
    img_a: np.ndarray,
    mask_a: np.ndarray,
    img_b: np.ndarray,
    mask_b: np.ndarray,
    seam: np.ndarray,
    band: float = 5.0,
) -> np.ndarray:
    """Take A on its side of the seam and B on the other, feathering only ``band`` px across it."""
    cols = mask_a.shape[1]
    a_is_left = np.argwhere(mask_a)[:, 1].mean() < np.argwhere(mask_b)[:, 1].mean()
    left_of_seam = np.arange(cols)[None, :] < seam[:, None]
    use_a = left_of_seam if a_is_left else ~left_of_seam
    both = mask_a & mask_b
    use_a = np.where(both, use_a, mask_a)
    alpha = cv2.GaussianBlur(use_a.astype(np.float32), (0, 0), band)
    alpha = np.where(both, alpha, use_a)[..., None]
    return np.clip(img_a * alpha + img_b * (1 - alpha), 0, 255).astype(np.uint8)
