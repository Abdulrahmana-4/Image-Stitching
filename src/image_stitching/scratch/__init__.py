"""From-scratch reference implementations of the stitching building blocks.

Written with NumPy for readability, not speed. The production pipeline
(:mod:`image_stitching.panorama`) uses the OpenCV equivalents.
"""

from __future__ import annotations

import numpy as np

from .blending import (
    feather_blend,
    find_vertical_seam,
    gain_compensate,
    overlap_difference,
    overlap_gain,
    seam_blend,
)
from .homography import apply_homography, compute_homography, ransac_homography
from .warping import bilinear_sample, compute_canvas, warp_image

__all__ = [
    "apply_homography",
    "bilinear_sample",
    "compute_canvas",
    "compute_homography",
    "feather_blend",
    "find_vertical_seam",
    "gain_compensate",
    "overlap_difference",
    "overlap_gain",
    "ransac_homography",
    "seam_blend",
    "stitch_pair",
    "warp_image",
]


def stitch_pair(
    img_a: np.ndarray,
    img_b: np.ndarray,
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Stitch ``img_b`` onto ``img_a`` (the reference) from matched points, entirely from scratch.

    RANSAC homography -> canvas -> inverse warp -> gain compensation -> DP seam blend.
    """
    H, _ = ransac_homography(pts_b, pts_a, rng=rng)
    T, shape = compute_canvas(img_a.shape, img_b.shape, H)
    warped_a, mask_a = warp_image(img_a, T, shape)
    warped_b, mask_b = warp_image(img_b, T @ H, shape)

    warped_b = gain_compensate(warped_b, mask_b, overlap_gain(warped_a, mask_a, warped_b, mask_b))
    overlap = mask_a & mask_b
    seam = find_vertical_seam(overlap_difference(warped_a, warped_b, overlap), overlap)
    return seam_blend(warped_a, mask_a, warped_b, mask_b, seam)
