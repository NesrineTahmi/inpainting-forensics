"""Create paired image/mask/map overlays for a TruFor INP-X sanity check.

For each dataset, selects the lowest- and highest-AP records for each edit
variant from the per-image evaluation CSV, then makes one paired figure per
record with standard and exchanged image/mask/map/overlay panels.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--per-image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")[:150]


def resized_map(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        prob = np.asarray(data["map"], dtype=np.float32)
    if prob.shape != shape:
        prob = F.interpolate(
            torch.from_numpy(prob)[None, None], size=shape,
            mode="bilinear", align_corners=True,
        )[0, 0].numpy()
    return prob


def select_records(metrics: list[dict[str, str]], split: str) -> list[tuple[str, str]]:
    selected: set[tuple[str, str]] = set()
    datasets = sorted({r["dataset"] for r in metrics if r["split"] == split})
    for dataset in datasets:
        for variant in ("standard", "exchanged"):
            candidates = [r for r in metrics
                          if r["split"] == split and r["dataset"] == dataset
                          and r["variant"] == variant]
            if not candidates:
                continue
            selected.add((dataset, min(candidates, key=lambda r: float(r["mask_ap"]))["record_name"])
                          )
            selected.add((dataset, max(candidates, key=lambda r: float(r["mask_ap"]))["record_name"])
                          )
    return sorted(selected)


def main() -> None:
    args = parse_args()
    predictions = read_csv(args.predictions)
    metrics = read_csv(args.per_image)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    indexed = {(r["split"], r["dataset"], r["record_name"]): r for r in predictions}
    selected = select_records(metrics, args.split)
    if not selected:
        raise ValueError(f"No per-image metric records for split {args.split}")

    index_rows = []
    for dataset, name in selected:
        record = indexed.get((args.split, dataset, name))
        if record is None:
            raise KeyError(f"No prediction CSV row for {args.split}/{dataset}/{name}")
        with Image.open(record["mask_path"]) as im:
            gt = np.asarray(im.convert("L")) > 127
        with Image.open(record["standard_path"]) as im:
            standard = np.asarray(im.convert("RGB"))
        with Image.open(record["exchanged_path"]) as im:
            exchanged = np.asarray(im.convert("RGB"))

        panels = []
        for variant, image, map_field in (
            ("standard", standard, "standard_prediction_path"),
            ("exchanged", exchanged, "exchanged_prediction_path"),
        ):
            prob = resized_map(Path(record[map_field]), gt.shape)
            if image.shape[:2] != gt.shape:
                image = np.asarray(Image.fromarray(image).resize(
                    (gt.shape[1], gt.shape[0]), Image.Resampling.BILINEAR))
            metric_row = next(r for r in metrics if r["split"] == args.split
                              and r["dataset"] == dataset and r["record_name"] == name
                              and r["variant"] == variant)
            panels.append((variant, image, prob, float(metric_row["mask_ap"])))

        fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
        for row_index, (variant, image, prob, ap) in enumerate(panels):
            axes[row_index, 0].imshow(image)
            axes[row_index, 0].set_title(f"{variant}: edited image")
            axes[row_index, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
            axes[row_index, 1].set_title("INP-X mask (white = edited)")
            axes[row_index, 2].imshow(prob, cmap="magma", vmin=0, vmax=1)
            axes[row_index, 2].set_title(f"TruFor map (mask AP={ap:.3f})")
            axes[row_index, 3].imshow(image)
            axes[row_index, 3].imshow(prob, cmap="magma", vmin=0, vmax=1, alpha=0.48)
            axes[row_index, 3].contour(gt, levels=[0.5], colors=["lime"], linewidths=0.8)
            axes[row_index, 3].set_title("Map overlay; green = mask edge")
            for axis in axes[row_index]:
                axis.axis("off")

        fig.suptitle(f"{args.split} | {dataset} | {name}", fontsize=12)
        output_path = args.output_dir / f"{safe_name(dataset)}__{safe_name(name)}.png"
        fig.savefig(output_path, dpi=140)
        plt.close(fig)
        index_rows.append({"split": args.split, "dataset": dataset,
                           "record_name": name, "figure_path": str(output_path)})

    with (args.output_dir / "index.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("split", "dataset", "record_name", "figure_path"))
        writer.writeheader()
        writer.writerows(index_rows)
    print(f"Created {len(index_rows)} paired overlay figures in {args.output_dir.resolve()}")
    print("For each dataset, selected lowest- and highest-AP records from both variants.")


if __name__ == "__main__":
    main()
