import cv2
import numpy as np

from image_stitching.scratch import (
    bilinear_sample,
    compute_canvas,
    feather_blend,
    find_vertical_seam,
    gain_compensate,
    overlap_gain,
    stitch_pair,
    warp_image,
)
from image_stitching.scratch.homography import apply_homography


def test_bilinear_sample_exact_on_pixels_and_midpoints():
    img = np.array([[0, 10], [20, 30]], dtype=float)
    vals, valid = bilinear_sample(img, np.array([0.0, 1.0, 0.5]), np.array([0.0, 1.0, 0.5]))
    np.testing.assert_allclose(vals, [0, 30, 15])
    assert valid.all()


def test_bilinear_sample_marks_outside_invalid():
    img = np.ones((4, 4))
    _, valid = bilinear_sample(img, np.array([-0.5, 3.5]), np.array([1.0, 1.0]))
    assert not valid.any()


def test_warp_image_matches_opencv(textured_image):
    H = np.array([[1.0, 0.05, 12.0], [-0.03, 0.95, 7.0], [1e-5, 2e-5, 1.0]])
    rows, cols = textured_image.shape[:2]
    ours, mask = warp_image(textured_image, H, (rows, cols))
    theirs = cv2.warpPerspective(textured_image, H, (cols, rows), flags=cv2.INTER_LINEAR)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    diff = np.abs(ours[inner] - theirs[inner].astype(float))
    assert diff.mean() < 1.0


def test_compute_canvas_contains_both_images():
    H = np.array([[1, 0, -300], [0, 1, 50], [0, 0, 1]], dtype=float)  # B sits 300 px left, 50 px down
    T, (rows, cols) = compute_canvas((400, 600, 3), (400, 600, 3), H)
    assert (rows, cols) == (450, 900)
    corners_b = apply_homography(T @ H, np.array([[0, 0], [600, 400]], dtype=float))
    assert corners_b.min() >= 0


def test_gain_detects_and_fixes_exposure(textured_image):
    img = textured_image.astype(float)
    mask = np.ones(img.shape[:2], bool)
    darker = img * 0.6
    gain = overlap_gain(img, mask, darker, mask)
    np.testing.assert_allclose(gain, 1 / 0.6, rtol=1e-6)
    np.testing.assert_allclose(gain_compensate(darker, mask, gain), np.clip(img, 0, 255), atol=1e-6)


def test_seam_stays_inside_overlap():
    rows, cols = 50, 100
    overlap = np.zeros((rows, cols), bool)
    overlap[:, 40:60] = True
    diff = np.random.default_rng(0).uniform(0, 50, (rows, cols)) * overlap
    seam = find_vertical_seam(diff, overlap)
    assert seam.shape == (rows,)
    assert np.all((seam >= 40) & (seam < 60))
    assert np.all(np.abs(np.diff(seam)) <= 1)  # a connected path


def test_feather_blend_of_identical_images_is_identity(textured_image):
    img = textured_image.astype(float)
    mask = np.ones(img.shape[:2], bool)
    np.testing.assert_array_equal(feather_blend(img, mask, img, mask), textured_image)


def test_stitch_pair_end_to_end(textured_image, rng):
    """Two overlapping crops of one image stitch back to the original width."""
    a, b = textured_image[:, :400], textured_image[:, 240:]
    xs, ys = rng.uniform(250, 390, 200), rng.uniform(10, 470, 200)
    pts_a = np.stack([xs, ys], axis=1)
    pts_b = pts_a - [240, 0]
    pano = stitch_pair(a, b, pts_a, pts_b, rng=rng)
    assert pano.shape[:2] == textured_image.shape[:2]
    assert np.abs(pano.astype(int) - textured_image.astype(int)).mean() < 2
