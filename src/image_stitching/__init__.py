"""Panorama stitching with OpenCV, plus from-scratch reference implementations."""

from .matching import LightGlueMatcher, SiftMatcher, create_matcher
from .panorama import StitchConfig, StitchError, StitchResult, stitch

__version__ = "0.1.0"

__all__ = [
    "LightGlueMatcher",
    "SiftMatcher",
    "StitchConfig",
    "StitchError",
    "StitchResult",
    "create_matcher",
    "stitch",
]
