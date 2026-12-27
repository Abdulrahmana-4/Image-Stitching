import numpy as np
import pytest

from image_stitching import StitchConfig, StitchError, stitch
from image_stitching.cli import main
from image_stitching.io import read_image
from image_stitching.synthetic import relative_rotation_errors

FAST = StitchConfig(work_megapix=0.3, seam_megapix=0.05, compose_megapix=0.3)


def test_stitch_example_images(example_middle_row):
    """Three neighbouring photos of the hard example, each with its own tilt, zoom and exposure."""
    views = example_middle_row[:3]
    images = [read_image(v["path"]) for v in views]
    result = stitch(images, config=FAST)
    assert sorted(result.indices) == [0, 1, 2]
    assert result.mode == "panorama"
    errs = relative_rotation_errors([c.R for c in result.cameras], [views[i]["R"] for i in result.indices])
    assert errs.max() < 0.5  # degrees
    pano = result.panorama
    assert pano.ndim == 3 and pano.dtype == np.uint8
    single_width = images[0].shape[1] * np.sqrt(0.3e6 / (images[0].shape[0] * images[0].shape[1]))
    assert pano.shape[1] > 1.3 * single_width  # wider than one input
    assert (pano.sum(axis=2) > 0).mean() > 0.6  # mostly real content, not empty canvas


def test_stitch_needs_two_images(textured_image):
    with pytest.raises(StitchError):
        stitch([textured_image])


def test_stitch_fails_cleanly_without_overlap(rng):
    noise = [rng.integers(0, 256, (240, 320, 3), dtype=np.uint8) for _ in range(2)]
    with pytest.raises(StitchError):
        stitch(noise, config=FAST)


def test_config_validation():
    with pytest.raises(ValueError):
        StitchConfig(warp="banana")
    with pytest.raises(ValueError):
        StitchConfig(mode="video")


def test_auto_mode_reassembles_flat_crops(textured_image):
    """Shifted crops of one flat image have no perspective: auto mode must switch to scans."""
    left, right = textured_image[:, :400], textured_image[:, 240:]
    result = stitch([right, left], config=StitchConfig(seam_megapix=0.05))
    assert result.mode == "scans"
    assert abs(result.panorama.shape[1] - textured_image.shape[1]) <= 4
    assert abs(result.panorama.shape[0] - textured_image.shape[0]) <= 4


def test_forced_panorama_mode_on_flat_crops_fails_cleanly(textured_image):
    left, right = textured_image[:, :400], textured_image[:, 240:]
    try:
        stitch([left, right], config=StitchConfig(mode="panorama", seam_megapix=0.05))
    except StitchError:
        pass  # a clear error is fine; crashing or exhausting memory is not


def test_cli_writes_panorama(example_middle_row, tmp_path):
    inputs = [str(v["path"]) for v in example_middle_row[:2]]
    out = tmp_path / "pano.jpg"
    code = main([*inputs, "-o", str(out), "--work-megapix", "0.3", "--seam-megapix", "0.05",
                 "--compose-megapix", "0.3"])
    assert code == 0
    assert read_image(out).shape[1] > 0


def test_cli_reports_missing_input(tmp_path):
    assert main([str(tmp_path / "missing.jpg"), str(tmp_path / "also-missing.jpg")]) == 1
