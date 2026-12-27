import cv2
import numpy as np
import pytest

from image_stitching.matching import SiftMatcher, build_pairwise, create_matcher, match_features


def test_sift_matches_shifted_crop(textured_image):
    matcher = SiftMatcher()
    a, b = textured_image[:, :400], textured_image[:, 200:]
    fa, fb = matcher.detect(a), matcher.detect(b)
    pairs = matcher.match(fa, fb)
    assert len(pairs) > 30
    shift = fa.keypoints[pairs[:, 0]] - fb.keypoints[pairs[:, 1]]
    assert np.median(shift[:, 0]) == pytest.approx(200, abs=0.5)
    assert np.median(shift[:, 1]) == pytest.approx(0, abs=0.5)


def test_sift_handles_featureless_image():
    matcher = SiftMatcher()
    blank = matcher.detect(np.zeros((100, 100, 3), np.uint8))
    assert len(blank.keypoints) == 0
    assert matcher.match(blank, blank).shape == (0, 2)


def test_build_pairwise_layout(textured_image):
    imgs = [textured_image[:, :400], textured_image[:, 200:], np.zeros((480, 400, 3), np.uint8)]
    features, pairwise = build_pairwise(imgs, match_features(imgs, SiftMatcher()))
    n = len(imgs)
    assert len(features) == n and len(pairwise) == n * n
    assert [f.img_idx for f in features] == [0, 1, 2]

    ab, ba = pairwise[0 * n + 1], pairwise[1 * n + 0]
    assert (ab.src_img_idx, ab.dst_img_idx) == (0, 1)
    assert (ba.src_img_idx, ba.dst_img_idx) == (1, 0)
    assert ab.confidence > 1.0 and ab.confidence == ba.confidence
    np.testing.assert_allclose(ab.H @ ba.H / (ab.H @ ba.H)[2, 2], np.eye(3), atol=1e-6)
    # H maps image 0 -> image 1: a point at x=300 in image 0 is x=100 in image 1
    p = cv2.perspectiveTransform(np.array([[[300.0, 50.0]]]), ab.H)[0, 0]
    np.testing.assert_allclose(p, [100, 50], atol=0.5)

    assert pairwise[0 * n + 2].confidence == 0  # blank image overlaps nothing


def test_create_matcher_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown matcher"):
        create_matcher("nope")
