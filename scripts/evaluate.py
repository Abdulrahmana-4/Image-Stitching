"""Stitch every scenario in one or more dataset folders and score the results.

    python scripts/evaluate.py data/benchmark/canary_wharf data/sources/opencv --out data/results

Each DATASET argument is a folder with one sub-folder per scenario. Results go to::

    data/results/
    |-- summary.md                     one table per dataset
    `-- <dataset>/<scenario>/
        |-- panorama.jpg               the stitched result
        `-- metrics.json               everything in the summary row, plus details

For scenarios with ``ground_truth.json`` (the true cameras) it measures:

* rotation error: for every pair of used cameras, the angle between the estimated
  and the true *relative* rotation (relative, because the panorama's overall
  orientation is arbitrary)
* focal error: estimated vs. true focal length, in percent
* whether every real view was used and every distractor left out

Scenarios without ground truth (real photos) report images used, mode and runtime.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from image_stitching import StitchConfig, StitchError, stitch
from image_stitching.io import collect_image_paths, megapix_scale, read_image, write_image
from image_stitching.synthetic import relative_rotation_errors


def score(gt: dict, result, used_names: list[str], config: StitchConfig) -> dict:
    """Compare the estimated cameras with the ground truth."""
    metrics = {}
    by_name = {c["file"]: c for c in gt["cameras"]}
    distractors = gt.get("distractors", [])
    if distractors:
        metrics["distractors_rejected"] = all(d not in used_names for d in distractors)
    if by_name:
        metrics["views_missing"] = [n for n in by_name if n not in used_names]
        pairs = [(cam, by_name[n]) for cam, n in zip(result.cameras, used_names, strict=True) if n in by_name]
        if len(pairs) >= 2:
            errs = relative_rotation_errors([c.R for c, _ in pairs], [np.asarray(t["R"]) for _, t in pairs])
            metrics["rot_err_mean_deg"] = round(float(errs.mean()), 3)
            metrics["rot_err_max_deg"] = round(float(errs.max()), 3)
            # Cameras are estimated at the work resolution: convert the true focal to that scale.
            scale = megapix_scale((gt["height"], gt["width"]), config.work_megapix)
            focal_err = [abs(c.focal - t["focal_px"] * scale) / (t["focal_px"] * scale) * 100 for c, t in pairs]
            metrics["focal_err_mean_pct"] = round(float(np.mean(focal_err)), 2)
    return metrics


def evaluate_scenario(folder: Path, config: StitchConfig) -> tuple[dict, np.ndarray | None]:
    gt_path = folder / "ground_truth.json"
    gt = json.loads(gt_path.read_text()) if gt_path.exists() else None
    paths = collect_image_paths([folder])
    row = {"scenario": folder.name, "images": len(paths),
           "description": gt["description"] if gt else "real photos"}

    start = time.perf_counter()
    try:
        result = stitch([read_image(p) for p in paths], config=config)
    except StitchError as e:
        row.update(status=f"FAILED: {e}", seconds=round(time.perf_counter() - start, 1))
        return row, None
    used_names = [paths[i].name for i in result.indices]
    row.update(seconds=round(time.perf_counter() - start, 1), used=len(used_names), mode=result.mode,
               size=f"{result.panorama.shape[1]}x{result.panorama.shape[0]}", status="ok",
               left_out=[p.name for p in paths if p.name not in used_names])
    if gt:
        row.update(score(gt, result, used_names, config))
    return row, result.panorama


COLUMNS = ["scenario", "images", "used", "mode", "rot_err_mean_deg", "rot_err_max_deg", "focal_err_mean_pct",
           "distractors_rejected", "seconds", "status"]


def markdown_table(rows: list[dict]) -> str:
    cols = [c for c in COLUMNS if any(c in r for r in rows)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", help="folders containing one sub-folder per scenario")
    parser.add_argument("--out", default="data/results", help="results folder (default: %(default)s)")
    parser.add_argument("--compose-megapix", type=float, default=-1.0, help="output resolution (default: full)")
    args = parser.parse_args()

    config = StitchConfig(compose_megapix=args.compose_megapix)
    out_root = Path(args.out)
    summary = ["# Benchmark results", ""]
    for dataset in map(Path, args.datasets):
        rows = []
        for folder in sorted(p for p in dataset.iterdir() if p.is_dir()):
            row, pano = evaluate_scenario(folder, config)
            rows.append(row)
            print(f"{dataset.name}/{folder.name}: {row['status']}, {row.get('used', 0)}/{row['images']} images, "
                  f"{row['seconds']} s")
            out = out_root / dataset.name / folder.name
            out.mkdir(parents=True, exist_ok=True)
            (out / "metrics.json").write_text(json.dumps(row, indent=2))
            if pano is not None:
                write_image(out / "panorama.jpg", pano)
        summary += [f"## {dataset.name}", "", markdown_table(rows), ""]

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    print(f"\nSummary: {out_root / 'summary.md'}")


if __name__ == "__main__":
    main()
