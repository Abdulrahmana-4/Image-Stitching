import cv2
import numpy as np
import pytest

from image_stitching.scratch import apply_homography, compute_homography, ransac_homography
from tests.conftest import random_homography


def test_apply_homography_identity_and_translation():
    pts = np.array([[0, 0], [10, 5], [-3, 7]], dtype=float)
    np.testing.assert_allclose(apply_homography(np.eye(3), pts), pts)
    T = np.array([[1, 0, 5], [0, 1, -2], [0, 0, 1]], dtype=float)
    np.testing.assert_allclose(apply_homography(T, pts), pts + [5, -2])


def test_apply_homography_divides_by_w():
    H = np.diag([2.0, 2.0, 2.0])  # same mapping as identity: scale cancels in X/W
    pts = np.array([[3.0, 4.0]])
    np.testing.assert_allclose(apply_homography(H, pts), pts)


def test_compute_homography_recovers_exact_transform(rng):
    H_true = random_homography(rng)
    src = rng.uniform(0, 1000, (20, 2))
    dst = apply_homography(H_true, src)
    np.testing.assert_allclose(compute_homography(src, dst), H_true, atol=1e-8)


def test_compute_homography_minimal_four_points(rng):
    H_true = random_homography(rng)
    src = np.array([[0, 0], [800, 0], [800, 600], [0, 600]], dtype=float)
    np.testing.assert_allclose(compute_homography(src, apply_homography(H_true, src)), H_true, atol=1e-8)


def test_compute_homography_rejects_too_few_points():
    with pytest.raises(ValueError):
        compute_homography(np.zeros((3, 2)), np.zeros((3, 2)))


def test_ransac_ignores_outliers_and_matches_opencv(rng):
    H_true = random_homography(rng)
    src = rng.uniform(0, 1000, (300, 2))
    dst = apply_homography(H_true, src) + rng.normal(0, 0.5, (300, 2))
    outliers = rng.choice(300, 90, replace=False)  # 30 % wrong matches
    dst[outliers] = rng.uniform(0, 1000, (90, 2))

    H, inliers = ransac_homography(src, dst, n_iters=500, rng=rng)

    assert not inliers[outliers].any() or inliers[outliers].mean() < 0.05
    assert inliers.sum() >= 200
    H_cv, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    probe = rng.uniform(0, 1000, (50, 2))
    np.testing.assert_allclose(apply_homography(H, probe), apply_homography(H_true, probe), atol=1.0)
    np.testing.assert_allclose(apply_homography(H, probe), apply_homography(H_cv, probe), atol=1.0)
