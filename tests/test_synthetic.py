import numpy as np
import pytest

from image_stitching import StitchConfig, stitch
from image_stitching.io import megapix_scale
from image_stitching.synthetic import (
    View,
    procedural_panorama,
    relative_rotation_errors,
    render,
    rotation_angle,
)


@pytest.fixture(scope="module")
def panorama() -> np.ndarray:
    return procedural_panorama(4096, np.random.default_rng(1))


def test_center_ray_hits_expected_panorama_pixel():
    # A tiny equirect where each column has its own colour: the camera's centre
    # pixel must show the column at the camera's yaw.
    eq = np.zeros((180, 360, 3), np.uint8)
    eq[..., 0] = np.arange(360)[None, :] % 256
    for yaw in (-90, 0, 45):
        img = render(eq, View(yaw), size=(64, 48))
        expected_col = int((yaw / 360 + 0.5) * 360)
        assert abs(int(img[24, 32, 0]) - expected_col % 256) <= 1


def test_pitch_up_looks_at_upper_rows():
    eq = np.zeros((180, 360, 3), np.uint8)
    eq[:90] = 255  # upper hemisphere white, lower black
    assert render(eq, View(0, pitch=30), size=(64, 48))[24, 32].mean() == 255
    assert render(eq, View(0, pitch=-30), size=(64, 48))[24, 32].mean() == 0


def test_relative_rotation_errors_ignore_global_rotation():
    true = [View(y, p, r).rotation for y, p, r in [(0, 0, 0), (30, 5, -3), (60, -10, 8)]]
    G = View(17, -12, 40).rotation  # arbitrary overall orientation
    np.testing.assert_allclose(relative_rotation_errors([G @ R for R in true], true), 0, atol=1e-6)
    np.testing.assert_allclose(relative_rotation_errors([(G @ R).T for R in true], true), 0, atol=1e-6)
    assert rotation_angle(View(10).rotation) == pytest.approx(10)


def test_stitch_recovers_true_camera_rotations(panorama):
    views = [View(yaw) for yaw in (-60, -30, 0, 30, 60)]
    size = (640, 480)
    images = [render(panorama, v, size) for v in views]
    config = StitchConfig(seam_megapix=0.05, compose_megapix=0.2)
    result = stitch(images, config=config)

    assert result.mode == "panorama"
    assert sorted(result.indices) == list(range(len(views)))
    errs = relative_rotation_errors([c.R for c in result.cameras], [views[i].rotation for i in result.indices])
    assert errs.max() < 0.5  # degrees

    scale = megapix_scale((size[1], size[0]), config.work_megapix)
    true_focal = views[0].focal(size[0]) * scale
    assert all(abs(c.focal - true_focal) / true_focal < 0.02 for c in result.cameras)
