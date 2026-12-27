"""Inverse warping with bilinear interpolation, from scratch (reference for ``cv2.warpPerspective``)."""

from __future__ import annotations

import numpy as np

from .homography import apply_homography


def bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``img`` at fractional positions by mixing the 4 surrounding pixels.

    Returns ``(values, valid)``; positions outside the image get value 0 and
    ``valid=False``.
    """
    h, w = img.shape[:2]
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    valid = (xs >= 0) & (ys >= 0) & (xs <= w - 1) & (ys <= h - 1)
    x0c, x1c = np.clip(x0, 0, w - 1), np.clip(x1, 0, w - 1)
    y0c, y1c = np.clip(y0, 0, h - 1), np.clip(y1, 0, h - 1)

    fx, fy = xs - x0, ys - y0
    if img.ndim == 3:
        fx, fy = fx[:, None], fy[:, None]
    img = img.astype(np.float64)
    top = img[y0c, x0c] * (1 - fx) + img[y0c, x1c] * fx
    bottom = img[y1c, x0c] * (1 - fx) + img[y1c, x1c] * fx
    out = top * (1 - fy) + bottom * fy
    out[~valid] = 0
    return out, valid


def warp_image(img: np.ndarray, H: np.ndarray, out_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Warp ``img`` by ``H`` into a canvas of ``out_shape = (rows, cols)``.

    Inverse warping: for every output pixel, ``H^-1`` says where it came from in
    ``img``. Unlike pushing source pixels forward, this leaves no holes.
    Returns the float image and a boolean coverage mask.
    """
    rows, cols = out_shape
    xs, ys = np.meshgrid(np.arange(cols), np.arange(rows))
    out_pts = np.stack([xs.ravel(), ys.ravel()], axis=1)
    src_pts = apply_homography(np.linalg.inv(H), out_pts)
    values, valid = bilinear_sample(img, src_pts[:, 0], src_pts[:, 1])
    return values.reshape(rows, cols, *img.shape[2:]), valid.reshape(rows, cols)


def compute_canvas(
    shape_a: tuple[int, ...], shape_b: tuple[int, ...], H: np.ndarray, limit: float | None = 1.5
) -> tuple[np.ndarray, tuple[int, int]]:
    """Canvas holding image A and image B warped by ``H`` (B -> A).

    Returns the translation ``T`` that moves everything to non-negative
    coordinates, and the canvas shape ``(rows, cols)``.

    On a flat plane, a point at angle t from A's centre lands at f * tan(t): as
    B's far edge approaches 90 degrees the canvas grows without bound. ``limit``
    keeps at most that many image sizes of canvas beyond each side of A
    (``None`` = unlimited); a sphere or cylinder avoids the problem altogether.
    """
    def corners(shape: tuple[int, ...]) -> np.ndarray:
        h, w = shape[:2]
        return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)

    pts = np.vstack([corners(shape_a), apply_homography(H, corners(shape_b))])
    eps = 1e-6  # so float noise like 640.0000001 doesn't round up to an extra pixel
    x_min, y_min = np.floor(pts.min(axis=0) + eps).astype(int)
    x_max, y_max = np.ceil(pts.max(axis=0) - eps).astype(int)
    if limit is not None:
        h, w = shape_a[:2]
        x_min, x_max = max(x_min, int(-limit * w)), min(x_max, int((1 + limit) * w))
        y_min, y_max = max(y_min, int(-limit * h)), min(y_max, int((1 + limit) * h))
    T = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
    return T, (int(y_max - y_min), int(x_max - x_min))
