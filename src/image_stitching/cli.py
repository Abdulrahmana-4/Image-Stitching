"""Command-line interface: ``image-stitching images/ -o panorama.jpg``."""

from __future__ import annotations

import argparse
import logging
import sys
import time

from . import __version__
from .io import collect_image_paths, read_image, write_image
from .matching import MATCHERS, create_matcher
from .panorama import CROPS, MODES, WARP_TYPES, StitchConfig, StitchError, stitch

log = logging.getLogger("image_stitching")


def build_parser() -> argparse.ArgumentParser:
    defaults = StitchConfig()
    p = argparse.ArgumentParser(prog="image-stitching", description="Stitch overlapping photos into a panorama.")
    p.add_argument("inputs", nargs="+", help="image files and/or directories of images")
    p.add_argument("-o", "--output", default="panorama.jpg", help="output file (default: %(default)s)")
    p.add_argument("--matcher", choices=sorted(MATCHERS), default="sift", help="feature matcher (default: %(default)s)")
    p.add_argument("--mode", choices=MODES, default=defaults.mode,
                   help="panorama (rotating camera), scans (flat subject) or auto (default: %(default)s)")
    p.add_argument("--warp", choices=WARP_TYPES, default=defaults.warp,
                   help="projection surface (default: %(default)s)")
    p.add_argument("--work-megapix", type=float, default=defaults.work_megapix,
                   help="resolution for registration (default: %(default)s)")
    p.add_argument("--seam-megapix", type=float, default=defaults.seam_megapix,
                   help="resolution for seam finding (default: %(default)s)")
    p.add_argument("--compose-megapix", type=float, default=defaults.compose_megapix,
                   help="output resolution per image, <= 0 for full (default: %(default)s)")
    p.add_argument("--conf-thresh", type=float, default=defaults.conf_thresh,
                   help="min confidence for two images to overlap (default: %(default)s)")
    p.add_argument("--no-wave-correction", action="store_true", help="disable horizon straightening")
    p.add_argument("--crop", choices=CROPS, default=defaults.crop,
                   help="rect: largest clean rectangle, bbox: whole content, none (default: %(default)s)")
    p.add_argument("-v", "--verbose", action="count", default=0, help="-v for info, -vv for debug")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    level = logging.WARNING - 10 * min(args.verbose + 1, 2)  # default INFO, -v DEBUG
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")

    try:
        paths = collect_image_paths(args.inputs)
        if len(paths) < 2:
            raise StitchError(f"need at least two images, got {len(paths)}")
        log.info("loading %d images", len(paths))
        images = [read_image(p) for p in paths]

        config = StitchConfig(
            work_megapix=args.work_megapix,
            seam_megapix=args.seam_megapix,
            compose_megapix=args.compose_megapix,
            conf_thresh=args.conf_thresh,
            mode=args.mode,
            warp=args.warp,
            wave_correction=not args.no_wave_correction,
            crop=args.crop,
        )
        start = time.perf_counter()
        result = stitch(images, create_matcher(args.matcher), config)
        write_image(args.output, result.panorama)
    except (StitchError, FileNotFoundError, ValueError, ImportError) as e:
        log.error("%s", e)
        return 1

    skipped = [paths[i].name for i in range(len(paths)) if i not in result.indices]
    if skipped:
        log.warning("not used (no overlap): %s", ", ".join(skipped))
    log.info("saved %s (%d x %d) in %.1fs", args.output, result.panorama.shape[1],
             result.panorama.shape[0], time.perf_counter() - start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
