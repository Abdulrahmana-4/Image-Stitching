"""Loading and saving images."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_image_paths(inputs: Iterable[str | Path]) -> list[Path]:
    """Expand files and directories into a sorted, de-duplicated list of image paths."""
    paths: list[Path] = []
    for item in map(Path, inputs):
        if item.is_dir():
            paths.extend(sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS))
        elif item.is_file():
            paths.append(item)
        else:
            raise FileNotFoundError(f"no such file or directory: {item}")
    return list(dict.fromkeys(paths))


def read_image(path: str | Path) -> np.ndarray:
    """Read a BGR image; unlike ``cv2.imread``, raise instead of returning ``None``.

    Uses ``imdecode`` so paths with non-ASCII characters work on Windows.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ValueError(f"could not read image: {path}")
    return img


def write_image(path: str | Path, img: np.ndarray, jpeg_quality: int = 95) -> None:
    """Write an image, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if path.suffix.lower() in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(path.suffix or ".png", img, params)
    if not ok:
        raise ValueError(f"could not encode image as {path.suffix}")
    buf.tofile(str(path))


def resize_to_megapixels(img: np.ndarray, megapixels: float) -> np.ndarray:
    """Downscale to at most ``megapixels`` MP (never upscales; ``<= 0`` keeps the size)."""
    scale = megapix_scale(img.shape, megapixels)
    if scale >= 1.0:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def megapix_scale(shape: tuple[int, ...], megapixels: float) -> float:
    """Scale factor that brings an image of ``shape`` down to ``megapixels`` (capped at 1)."""
    if megapixels <= 0:
        return 1.0
    return min(1.0, float(np.sqrt(megapixels * 1e6 / (shape[0] * shape[1]))))
