"""Evaluate saved TruFor INP-X predictions against masks.

Project evaluation protocol: image-level ROC-AUC and classification metrics at
a fixed/validation-selected score threshold; edited-image mask AP and macro mean
IoU; and an interior/ring IoU diagnostic. The manifest validation split is used
for threshold selection, and test is reserved for final reporting.

Note: this is intentionally distinct from the official TruFor ``metrics.py``,
which excludes a boundary band around the ground truth and takes the maximum
between F1 and inverse-polarity F1. INP-X masks are exact edit masks with
verified foreground polarity, so the full-mask AP/IoU protocol is used here
instead; the interior/ring diagnostic provides the boundary breakdown.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_erosion
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from sklearn.metrics import precision_score, recall_score, roc_auc_score

REQUIRED_FIELDS = (
    "split", "dataset", "source_key", "record_name", "real_path",
    "standard_path", "exchanged_path", "mask_path", "real_score",
    "standard_score", "exchanged_score", "standard_prediction_path",
    "exchanged_prediction_path",
)
VARIANTS = {
    "standard": ("standard_score", "standard_prediction_path"),
    "exchanged": ("exchanged_score", "exchanged_prediction_path"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("validation", "test"),
                        default=("validation", "test"))
    parser.add_argument("--mask-thresholds", nargs="+", type=float,
                        default=(0.3, 0.5, 0.7))
    parser.add_argument("--classification-thresholds", nargs="+", type=float,
                        default=tuple(round(x / 100, 2) for x in range(5, 100, 5)))
    return parser.parse_args()


def read_rows(path: Path, splits: set[str]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = set(REQUIRED_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Prediction CSV missing columns: {sorted(missing)}")
        rows = [r for r in reader if r["split"] in splits]
    if not rows:
        raise ValueError(f"No prediction rows found for {sorted(splits)}")
    return rows


def load_map(path: Path, target_shape: tuple[int, int]) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Prediction map not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        if "map" not in data:
            raise KeyError(f"No 'map' array in {path}")
        probability = np.asarray(data["map"], dtype=np.float32)
    if probability.ndim != 2:
        raise ValueError(f"Expected a 2-D localization map in {path}; got {probability.shape}")
    if not np.isfinite(probability).all():
        raise ValueError(f"Non-finite localization values in {path}")
    if probability.shape != target_shape:
        # Resize continuous probability maps bilinearly before mask comparison.
        probability = F.interpolate(
            torch.from_numpy(probability)[None, None], size=target_shape,
            mode="bilinear", align_corners=True,
        )[0, 0].numpy()
    return probability


def binary_iou(pred: np.ndarray, truth: np.ndarray) -> float:
    union = np.logical_or(pred, truth).sum()
    return float(np.logical_and(pred, truth).sum() / union) if union else 1.0


def boundary_regions(truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    area = int(truth.sum())
    if area == 0:
        return np.zeros_like(truth), np.zeros_like(truth)
    width = int(np.clip(0.15 * np.sqrt(area), 3, 25))
    interior = binary_erosion(truth, iterations=width)
    ring = np.logical_and(truth, np.logical_not(interior))
    return interior, ring


def classification_metrics(rows: list[dict[str, str]], variant: str,
                           threshold: float) -> dict[str, float]:
    score_field, _ = VARIANTS[variant]
    # As in the teammate evaluator, each edited record contributes its paired
    # original score. Originals repeated across edit records remain repeated.
    truth = np.asarray([0] * len(rows) + [1] * len(rows), dtype=np.uint8)
    scores = np.asarray(
        [float(r["real_score"]) for r in rows]
        + [float(r[score_field]) for r in rows], dtype=np.float64,
    )
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite detection score for {variant}")
    predicted = scores >= threshold
    return {
        "roc_auc": float(roc_auc_score(truth, scores)),
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
    }


def main() -> None:
    args = parse_args()
    if any(not 0 <= t <= 1 for t in (*args.mask_thresholds,
                                      *args.classification_thresholds)):
        raise ValueError("All thresholds must be between 0 and 1")
    rows = read_rows(args.predictions, set(args.splits))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Cache each mask/map pair for per-image metric calculations.
    per_image: list[dict[str, object]] = []
    for i, row in enumerate(rows, 1):
        mask_path = Path(row["mask_path"])
        if not mask_path.is_file():
            raise FileNotFoundError(f"Mask not found: {mask_path}")
        with Image.open(mask_path) as im:
            gt = np.asarray(im.convert("L"), dtype=np.uint8) > 127
        if not gt.any() or gt.all():
            raise ValueError(f"Mask is empty or full: {mask_path}")
        interior, ring = boundary_regions(gt)
        for variant, (_, map_field) in VARIANTS.items():
            pred_map = load_map(Path(row[map_field]), gt.shape)
            metrics: dict[str, object] = {
                "split": row["split"], "dataset": row["dataset"],
                "source_key": row["source_key"], "record_name": row["record_name"],
                "variant": variant, "mask_path": row["mask_path"],
                "prediction_path": row[map_field],
                "real_score": float(row["real_score"]),
                "edited_score": float(row[VARIANTS[variant][0]]),
                "mask_ap": float(average_precision_score(gt.ravel(), pred_map.ravel())),
            }
            for threshold in args.mask_thresholds:
                pred = pred_map > threshold
                suffix = f"{threshold:.2f}"
                metrics[f"full_iou_{suffix}"] = binary_iou(pred, gt)
                metrics[f"interior_iou_{suffix}"] = (
                    binary_iou(np.logical_and(pred, interior), interior)
                    if interior.any() else float("nan")
                )
                metrics[f"ring_iou_{suffix}"] = (
                    binary_iou(np.logical_and(pred, ring), ring)
                    if ring.any() else float("nan")
                )
            per_image.append(metrics)
        if i % 250 == 0 or i == len(rows):
            print(f"Evaluated masks for {i}/{len(rows)} records", flush=True)

    summary: list[dict[str, object]] = []
    selected_class: dict[str, float] = {}
    selected_mask: dict[str, float] = {}
    for variant in VARIANTS:
        val_rows = [r for r in rows if r["split"] == "validation"]
        if val_rows:
            selected_class[variant] = max(
                sorted(set(args.classification_thresholds)),
                key=lambda t: classification_metrics(val_rows, variant, t)["f1"],
            )
            val_maps = [p for p in per_image
                        if p["split"] == "validation" and p["variant"] == variant]
            selected_mask[variant] = max(
                sorted(set(args.mask_thresholds)),
                key=lambda t: float(np.mean([p[f"full_iou_{t:.2f}"] for p in val_maps])),
            )

        for split in args.splits:
            split_rows = [r for r in rows if r["split"] == split]
            if not split_rows:
                continue
            image_rows = [p for p in per_image
                          if p["split"] == split and p["variant"] == variant]
            groups = ["all", *sorted({r["dataset"] for r in split_rows})]
            for dataset in groups:
                class_group = (split_rows if dataset == "all" else
                               [r for r in split_rows if r["dataset"] == dataset])
                image_group = (image_rows if dataset == "all" else
                               [p for p in image_rows if p["dataset"] == dataset])
                for label, threshold in [("fixed_0.50", 0.5)]:
                    summary.append({
                        "task": "classification", "split": split, "dataset": dataset,
                        "variant": variant, "threshold_source": label,
                        "threshold": threshold, "n_records": len(class_group),
                        **classification_metrics(class_group, variant, threshold),
                    })
                if variant in selected_class:
                    threshold = selected_class[variant]
                    summary.append({
                        "task": "classification", "split": split, "dataset": dataset,
                        "variant": variant, "threshold_source": "validation_max_f1",
                        "threshold": threshold, "n_records": len(class_group),
                        **classification_metrics(class_group, variant, threshold),
                    })

                for threshold in sorted(set(args.mask_thresholds)):
                    suffix = f"{threshold:.2f}"
                    summary.append({
                        "task": "localization", "split": split, "dataset": dataset,
                        "variant": variant, "threshold_source": "fixed_grid",
                        "threshold": threshold, "n_records": len(image_group),
                        "full_miou": float(np.mean([p[f"full_iou_{suffix}"] for p in image_group])),
                        "mask_ap": float(np.mean([p["mask_ap"] for p in image_group])),
                        "interior_miou": float(np.nanmean([p[f"interior_iou_{suffix}"] for p in image_group])),
                        "ring_miou": float(np.nanmean([p[f"ring_iou_{suffix}"] for p in image_group])),
                    })
                if variant in selected_mask:
                    threshold = selected_mask[variant]
                    suffix = f"{threshold:.2f}"
                    summary.append({
                        "task": "localization", "split": split, "dataset": dataset,
                        "variant": variant, "threshold_source": "validation_max_mIoU",
                        "threshold": threshold, "n_records": len(image_group),
                        "full_miou": float(np.mean([p[f"full_iou_{suffix}"] for p in image_group])),
                        "mask_ap": float(np.mean([p["mask_ap"] for p in image_group])),
                        "interior_miou": float(np.nanmean([p[f"interior_iou_{suffix}"] for p in image_group])),
                        "ring_miou": float(np.nanmean([p[f"ring_iou_{suffix}"] for p in image_group])),
                    })

    write_csv(args.output_dir / "per_image_metrics.csv", per_image)
    write_csv(args.output_dir / "summary_metrics.csv", summary)
    print(f"Wrote {len(per_image)} per-image variant rows and {len(summary)} summary rows")
    print(f"Results: {args.output_dir.resolve()}")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
