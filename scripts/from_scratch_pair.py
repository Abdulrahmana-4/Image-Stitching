"""Stitch two images using only the from-scratch NumPy implementations.

    python scripts/from_scratch_pair.py \\
        examples/artist_workshop/images/IMG_6889.jpg examples/artist_workshop/images/IMG_6674.jpg -o pair.jpg

Slower than the OpenCV pipeline and limited to two images on a flat plane;
it is here to see every step of src/image_stitching/scratch/ working.
"""

import argparse

import cv2
import numpy as np

from image_stitching.io import read_image, resize_to_megapixels, write_image
from image_stitching.matching import SiftMatcher
from image_stitching.scratch import stitch_pair


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", help="image A, kept fixed")
    parser.add_argument("other", help="image B, warped onto A")
    parser.add_argument("-o", "--output", default="pair.jpg")
    parser.add_argument("--megapix", type=float, default=0.75, help="working resolution (default: %(default)s)")
    args = parser.parse_args()

    img_a = resize_to_megapixels(read_image(args.reference), args.megapix)
    img_b = resize_to_megapixels(read_image(args.other), args.megapix)

    matcher = SiftMatcher()
    fa, fb = matcher.detect(img_a), matcher.detect(img_b)
    pairs = matcher.match(fa, fb)
    print(f"{len(pairs)} SIFT matches")

    pano = stitch_pair(img_a, img_b, fa.keypoints[pairs[:, 0]], fb.keypoints[pairs[:, 1]],
                       rng=np.random.default_rng(0))
    x, y, w, h = cv2.boundingRect((pano.sum(axis=2) > 0).astype(np.uint8))
    write_image(args.output, pano[y:y + h, x:x + w])
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
