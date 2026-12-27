"""Synthetic views with known ground truth, for testing and benchmarking.

A virtual pinhole camera looks at an equirectangular 360-degree panorama with a
chosen orientation and focal length. Because the true rotation of every view is
known, a stitcher's camera estimates can be scored exactly.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class View:
    yaw: float
    """Degrees, + turns right."""
    pitch: float = 0.0
    """Degrees, + tilts up."""
    roll: float = 0.0
    """Degrees around the optical axis."""
    hfov: float = 65.0
    """Horizontal field of view in degrees."""
    gain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Per-channel (B, G, R) exposure multiplier."""

    def focal(self, width: int) -> float:
        return (width / 2) / np.tan(np.radians(self.hfov) / 2)

    @property
    def rotation(self) -> np.ndarray:
        """Camera-to-world rotation (camera axes: x right, y down, z forward)."""
        y, p, r = np.radians([self.yaw, self.pitch, self.roll])
        R_yaw = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        R_pitch = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
        R_roll = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
        return R_yaw @ R_pitch @ R_roll


def render(equirect: np.ndarray, view: View, size: tuple[int, int] = (1024, 768)) -> np.ndarray:
    """Image seen by a pinhole camera of ``size = (width, height)`` looking at the panorama."""
    width, height = size
    eh, ew = equirect.shape[:2]
    f = view.focal(width)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    rays = np.stack([(u - width / 2) / f, (v - height / 2) / f, np.ones_like(u)], axis=-1)
    world = rays @ view.rotation.T  # every pixel's viewing ray, in world coordinates
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    lon = np.arctan2(x, z)  # -pi..pi, 0 = straight ahead
    lat = np.arctan2(-y, np.hypot(x, z))  # -pi/2..pi/2, + = up
    map_x = ((lon / (2 * np.pi) + 0.5) * ew).astype(np.float32)
    map_y = ((0.5 - lat / np.pi) * eh).astype(np.float32)
    img = cv2.remap(equirect, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    if view.gain != (1.0, 1.0, 1.0):
        img = np.clip(img * np.array(view.gain), 0, 255).astype(np.uint8)
    return img


def procedural_panorama(width: int = 4096, rng: np.random.Generator | None = None) -> np.ndarray:
    """A random but richly textured equirectangular image (no download needed)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    height = width // 2
    img = np.full((height, width, 3), 127, np.uint8)
    for _ in range(width * 2):
        center = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        cv2.circle(img, center, int(rng.integers(2, width // 150)), color, -1, cv2.LINE_AA)
    return img


def rotation_angle(R: np.ndarray) -> float:
    """Rotation angle of a 3x3 rotation matrix, in degrees.

    atan2(sin, cos) instead of arccos(cos), which is imprecise near 0 degrees.
    """
    sin = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    cos = (np.trace(R) - 1) / 2
    return float(np.degrees(np.arctan2(sin, cos)))


def relative_rotation_errors(estimated: Sequence[np.ndarray], true: Sequence[np.ndarray]) -> np.ndarray:
    """Error of every pairwise relative rotation, in degrees.

    Relative rotations are compared because a panorama's overall orientation is
    arbitrary. Both storage conventions (camera->world and world->camera) are
    tried for the estimates and the consistent one is returned.
    """
    pairs = list(itertools.combinations(range(len(true)), 2))
    best = None
    for transpose in (False, True):
        est = [np.asarray(R, dtype=np.float64).T if transpose else np.asarray(R, dtype=np.float64)
               for R in estimated]
        errs = np.array([rotation_angle((est[i].T @ est[j]).T @ (true[i].T @ true[j])) for i, j in pairs])
        if best is None or errs.mean() < best.mean():
            best = errs
    return best
