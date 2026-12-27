# Image Stitching

I built this to stitch overlapping photos into one panorama. You give it a folder of photos in any order, and it works out where each one belongs, even when the photos are dark, tilted, barely overlapping or mixed with photos that don't belong.

![360-degree panorama of an artist's studio](examples/artist_workshop/result/panorama.jpg)

## Examples

I made every example hard on purpose. Each folder has the input photos in `images/` and my result in `result/`. All of them use shuffled, meaningless file names, so the order has to be worked out from the images.

```bash
image-stitching examples/<name>/images -o examples/<name>/result/panorama.jpg
```

### [Artist workshop](examples/artist_workshop): a whole room, everything at once

21 photos covering the full sphere in 3 rows: straight ahead, up at a blank white ceiling, and down at a repetitive parquet floor. Every photo has its own tilt, zoom, exposure and white balance, plus noise. One of them (`IMG_9481.jpg`) is a street that doesn't belong; it gets detected and left out. The result is the panorama at the top.

### [Night city](examples/night_city): dark and noisy

![Night panorama of Shanghai](examples/night_city/result/panorama.jpg)

10 photos of a full turn at night, each badly underexposed (22–40 % brightness) with heavy sensor noise. Large parts are empty sky and a repetitive wooden deck.

### [Tiny overlap](examples/tiny_overlap): neighbours share only 20 %

![Street panorama](examples/tiny_overlap/result/panorama.jpg)

12 photos of a full turn on a sunny street. Each photo covers 38°, and its neighbour is 30° further, so only about 8° of it is shared.

### [Looking up](examples/looking_up): from the street to the sky

<img src="examples/looking_up/result/panorama.jpg" width="49%"> <img src="examples/scanned_poster/result/panorama.jpg" width="49%">

12 photos in 3 columns and 4 rows, tilting from the street up to the sky between glass towers. Glass facades repeat the same window grid everywhere, which is exactly where wrong matches come from.

### [Scanned poster](examples/scanned_poster): flat scans (right image above)

9 scans of a wall of paintings. Each scan is rotated (up to ±8°), scaled (±15 %) and lit unevenly, like a flatbed scanner. There is no perspective here, so the stitcher switches to its flat scan mode by itself.

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/Abdulrahmana-4/Image-Stitching.git
cd Image-Stitching
python -m venv .venv
.venv/Scripts/activate        # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e .
```

## Usage

```bash
image-stitching path/to/photos -o panorama.jpg
```

Inputs can be image files, folders or both. Photos that don't overlap the rest are left out with a warning.

| Option              | Default     | Meaning                                                            |
| ------------------- | ----------- | ------------------------------------------------------------------ |
| `--mode`            | `auto`      | `panorama` (rotating camera), `scans` (flat subject) or `auto`     |
| `--warp`            | `spherical` | Projection surface: `spherical`, `cylindrical`, `plane`, ...       |
| `--crop`            | `rect`      | `rect`: largest clean rectangle, `bbox`: all content, `none`       |
| `--compose-megapix` | `-1` (full) | Output resolution per input photo                                  |
| `--work-megapix`    | `0.6`       | Resolution used for matching and camera estimation                 |
| `--conf-thresh`     | `1.0`       | How confident a match must be for two photos to count as overlapping |
| `--matcher`         | `sift`      | Feature matcher (`lightglue` is experimental)                      |

From Python:

```python
from image_stitching import stitch
from image_stitching.io import collect_image_paths, read_image, write_image

images = [read_image(p) for p in collect_image_paths(["examples/night_city/images"])]
result = stitch(images)
write_image("panorama.jpg", result.panorama)
```

## How it works

1. **Match**: I find SIFT features in every photo and match every pair, checked with a MAGSAC homography. Before detection, each photo gets a light blur and local contrast equalization (CLAHE); without it, dark night photos lose most of their features. Pairs with enough consistent matches count as overlapping, so the input order doesn't matter.
2. **Cameras**: for a camera that only rotates, every pair's homography is `H = K R K⁻¹`. I estimate one focal length `K` and rotation `R` per photo and refine them all together with bundle adjustment. Then I check every pair against the result: pairs that disagree (false matches on repeating patterns such as window grids) are dropped and the cameras estimated again.
3. **Flat subjects**: maps, posters and documents scanned piece by piece have no perspective. If a flat model (shift, rotation, scale) explains the matches as well as a perspective one, I switch to scan mode.
4. **Project**: photos are warped onto a sphere, so a full 360° turn fits, and the horizon is straightened.
5. **Exposure**: colour gains per photo, then brightness gains per 32×32 block.
6. **Seams and blending**: a graph cut puts each seam where neighbouring photos agree, and multi-band blending hides it without ghosting.
7. **Crop**: the result is cut to the largest rectangle with no empty pixels.

Matching and camera estimation run at 0.6 MP and seams at 0.1 MP (less if the warped photos get very large); only the final warp and blend run at full resolution.

## Accuracy

I render the test scenes from 360° photos with a virtual camera, so I know each photo's true rotation and focal length and can measure the result instead of judging it by eye.

| Scenario | Photos | Used | Rotation error, mean / max | Focal length error |
|---|---|---|---|---|
| Rotation sweep (180°) | 7 | 7 | 0.027° / 0.062° | 0.07 % |
| Full 360° | 12 | 12 | 0.010° / 0.021° | 0.01 % |
| Two rows | 10 | 10 | 0.018° / 0.029° | 0.04 % |
| Tilted camera | 7 | 7 | 0.026° / 0.055° | 0.06 % |
| Exposure chaos | 7 | 7 | 0.029° / 0.066° | 0.07 % |
| Mixed zoom (50–80°) | 7 | 7 | 0.033° / 0.078° | 0.08 % |
| Noise + heavy JPEG | 7 | 7 | 0.061° / 0.138° | 0.10 % |
| Intruder | 6 | 5 ✓ | 0.015° / 0.029° | 0.05 % |
| Everything at once, city square | 21 | 20 ✓ | 0.029° / 0.075° | 0.02 % |
| Everything at once, artist workshop | 21 | 20 ✓ | 0.027° / 0.053° | 0.02 % |
| Night city | 10 | 10 | 0.075° / 0.175° | 0.08 % |
| Tiny overlap | 12 | 12 | 0.018° / 0.034° | 0.02 % |
| Looking up | 12 | 12 | 0.012° / 0.028° | 0.02 % |

Rotation error is the angle between the estimated and the true rotation of every pair of photos; one pixel is about 0.06°. ✓ = intruder left out. Real photo sets from OpenCV's test data (harbour, cathedral, mountains, newspaper, maps, bridge) all stitch as well.

I measured these with [`scripts/evaluate.py`](scripts/evaluate.py). It takes a folder with one sub-folder per scene, each holding the photos and a `ground_truth.json` with the true cameras ([example](tests/data/artist_workshop_ground_truth.json)):

```bash
python scripts/evaluate.py path/to/scenes --out results
```

## From scratch

I also wrote the core steps myself in NumPy, in [`src/image_stitching/scratch/`](src/image_stitching/scratch), while following Shree Nayar's [*First Principles of Computer Vision: Image Stitching*](https://www.youtube.com/playlist?list=PL2zRqk16wsdp8KbDfHKvPYNGF2L-zQASc) lectures. My tests check each one against its OpenCV equivalent.

| File            | Contents                                                | OpenCV equivalent       |
| --------------- | ------------------------------------------------------- | ----------------------- |
| `homography.py` | homogeneous coordinates, normalized DLT, RANSAC         | `cv2.findHomography`    |
| `warping.py`    | inverse warping, bilinear interpolation                 | `cv2.warpPerspective`   |
| `blending.py`   | feathering, gain compensation, dynamic-programming seam | `cv2.detail` blending   |

```bash
python scripts/from_scratch_pair.py examples/artist_workshop/images/IMG_6889.jpg examples/artist_workshop/images/IMG_6674.jpg -o pair.jpg
```

## Project layout

```
src/image_stitching/   the stitcher (panorama.py, matching.py, cli.py, ...) and scratch/
examples/<name>/       images/ and result/ for each example
scripts/               accuracy evaluation and from-scratch demo
tests/                 pytest suite
```

Development: `pip install -e ".[dev]"`, then `pytest` and `ruff check .`

## Credits

- Examples and test scenes are rendered from CC0 360° photos on [Poly Haven](https://polyhaven.com): [Artist Workshop](https://polyhaven.com/a/artist_workshop) (Oliksiy Yakovlyev), [Shanghai Bund](https://polyhaven.com/a/shanghai_bund) (Greg Zaal), [Urban Street 04](https://polyhaven.com/a/urban_street_04) and [Canary Wharf](https://polyhaven.com/a/canary_wharf) (Andreas Mischok), [Wide Street 01](https://polyhaven.com/a/wide_street_01) (Sergej Majboroda).
- Real photo sets: OpenCV's [stitching test data](https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching).
- M. Brown and D. Lowe, *Automatic Panoramic Image Stitching using Invariant Features*, IJCV 2007.
