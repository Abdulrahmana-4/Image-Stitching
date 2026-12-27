import json
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_IMAGES = ROOT / "examples" / "artist_workshop" / "images"
EXAMPLE_TRUTH = ROOT / "tests" / "data" / "artist_workshop_ground_truth.json"


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def textured_image(rng) -> np.ndarray:
    """Random blobs: plenty of distinctive, non-repeating texture for feature detectors."""
    img = np.full((480, 640, 3), 127, np.uint8)
    for _ in range(400):
        center = tuple(int(v) for v in rng.integers(0, (640, 480)))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        cv2.circle(img, center, int(rng.integers(3, 25)), color, -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


@pytest.fixture
def example_middle_row() -> list[dict]:
    """True cameras of the example's middle row, left to right (neighbours overlap)."""
    cameras = json.loads(EXAMPLE_TRUTH.read_text())["cameras"]
    row = sorted((c for c in cameras if abs(c["pitch"]) < 10), key=lambda c: c["yaw"])
    return [{**c, "path": EXAMPLE_IMAGES / c["file"], "R": np.asarray(c["R"])} for c in row]


def random_homography(rng: np.random.Generator) -> np.ndarray:
    """A mild, realistic perspective transform."""
    H = np.eye(3)
    H[:2, :2] += rng.normal(0, 0.1, (2, 2))
    H[:2, 2] = rng.normal(0, 30, 2)
    H[2, :2] = rng.normal(0, 1e-4, 2)
    return H / H[2, 2]
