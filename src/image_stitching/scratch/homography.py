"""Homography estimation from scratch: homogeneous coordinates, DLT and RANSAC.

Reference implementation for learning; the production pipeline uses
``cv2.findHomography``. ``tests/test_scratch_homography.py`` checks the two agree.
"""

from __future__ import annotations

import numpy as np


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map points ``(N, 2)`` through a 3x3 homography.

    Points are lifted to homogeneous coordinates ``(x, y, 1)``, multiplied by
    ``H`` and divided by the resulting ``W``. That division is what lets a
    homography model perspective (parallel lines converging).
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    out = pts_h @ H.T
    return out[:, :2] / out[:, 2:3]


def _normalization_transform(pts: np.ndarray) -> np.ndarray:
    """Similarity transform moving ``pts`` to zero mean and average distance sqrt(2).

    Pixel coordinates (~1000) and the constant 1 in the DLT matrix differ by
    orders of magnitude, which makes the SVD numerically poor. Normalizing
    first (Hartley, 1997) fixes that.
    """
    mean = pts.mean(axis=0)
    mean_dist = np.linalg.norm(pts - mean, axis=1).mean()
    s = np.sqrt(2) / mean_dist if mean_dist > 0 else 1.0
    return np.array([[s, 0, -s * mean[0]], [0, s, -s * mean[1]], [0, 0, 1]])


def compute_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares homography with ``dst ~ H @ src`` using the normalized DLT.

    Each correspondence ``(x, y) -> (x', y')`` gives two linear equations in the
    9 entries ``h`` of ``H``::

        [x, y, 1, 0, 0, 0, -x'x, -x'y, -x'] . h = 0
        [0, 0, 0, x, y, 1, -y'x, -y'y, -y'] . h = 0

    ``H`` is only defined up to scale (8 degrees of freedom), so 4 points are
    the minimum. The ``h`` with ``|h| = 1`` minimizing ``|A h|`` is the right
    singular vector of ``A`` with the smallest singular value.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 point correspondences of equal length")

    T_src, T_dst = _normalization_transform(src), _normalization_transform(dst)
    s, d = apply_homography(T_src, src), apply_homography(T_dst, dst)

    x, y, xp, yp = s[:, 0], s[:, 1], d[:, 0], d[:, 1]
    zeros, ones = np.zeros_like(x), np.ones_like(x)
    rows_x = np.stack([x, y, ones, zeros, zeros, zeros, -xp * x, -xp * y, -xp], axis=1)
    rows_y = np.stack([zeros, zeros, zeros, x, y, ones, -yp * x, -yp * y, -yp], axis=1)
    A = np.vstack([rows_x, rows_y])

    _, _, Vt = np.linalg.svd(A)
    H_norm = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_norm @ T_src  # undo the normalization
    return H / H[2, 2]


def ransac_homography(
    src: np.ndarray,
    dst: np.ndarray,
    n_iters: int = 2000,
    thresh: float = 3.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Robust homography: fit to random 4-point samples, keep the one most points agree with.

    Returns ``(H, inliers)`` where ``inliers`` is a boolean mask over the input
    matches. ``H`` is refit on all inliers of the best sample.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) < 4:
        raise ValueError("need at least 4 matches")
    rng = rng if rng is not None else np.random.default_rng()

    best_inliers = np.zeros(len(src), dtype=bool)
    for _ in range(n_iters):
        idx = rng.choice(len(src), 4, replace=False)
        try:
            H = compute_homography(src[idx], dst[idx])
        except (np.linalg.LinAlgError, ZeroDivisionError, FloatingPointError):
            continue  # degenerate sample, e.g. 3 collinear points
        with np.errstate(divide="ignore", invalid="ignore"):
            errors = np.linalg.norm(apply_homography(H, src) - dst, axis=1)
        inliers = errors < thresh
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    if best_inliers.sum() < 4:
        raise RuntimeError("RANSAC found no consistent homography")
    return compute_homography(src[best_inliers], dst[best_inliers]), best_inliers
