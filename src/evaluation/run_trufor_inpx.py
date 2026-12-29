"""Run pretrained TruFor on the paired INP-X manifest.

The mask is recorded for later evaluation and is never passed to TruFor.
Original-image maps are not saved because only original scores are needed for
image-level detection. Standard and exchanged maps/confidence maps are stored
as compressed NPZ files.

Run from the project root, for example:

    python src/evaluation/run_trufor_inpx.py \
        --manifest manifests/source_disjoint_split.csv \
        --model-file .local_models/trufor/trufor.pth.tar \
        --splits validation test
        
Use --limit-records 3 and a separate --output-dir for a small pilot run.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRUFOR_SOURCE = PROJECT_ROOT / "models" / "trufor" / "test_docker" / "src"
DEFAULT_MANIFEST = PROJECT_ROOT / "manifests" / "source_disjoint_split.csv"
DEFAULT_MODEL = PROJECT_ROOT / ".local_models" / "trufor" / "trufor.pth.tar"
DEFAULT_OUTPUT = PROJECT_ROOT / "experiments" / "results" / "trufor"

INPUT_FIELDS = (
    "split", "dataset", "source_key", "record_name", "real_path",
    "standard_path", "exchanged_path", "mask_path",
)
OUTPUT_FIELDS = (
    "split", "dataset", "source_key", "record_name", "real_path",
    "standard_path", "exchanged_path", "mask_path", "real_score",
    "standard_score", "exchanged_score", "standard_prediction_path",
    "exchanged_prediction_path",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--path-remap", action="append", default=[], metavar="OLD=NEW",
        help="Rewrite a manifest path prefix for the current machine; may be repeated",
    )
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--splits", nargs="+", choices=("train", "validation", "test"),
        default=("validation", "test"),
        help="manifest splits to evaluate (default: validation test)",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto",
        help="auto uses CUDA when available, otherwise CPU",
    )
    parser.add_argument(
        "--limit-records", type=int, default=None,
        help="process at most this many manifest records per selected split",
    )
    parser.add_argument(
        "--save-noiseprint", action="store_true",
        help="also include the Noiseprint++ array in edited-image NPZ files",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="replace predictions.csv and any same-named prediction maps",
    )
    args = parser.parse_args()
    if args.limit_records is not None and args.limit_records < 1:
        parser.error("--limit-records must be positive")
    return args


def parse_path_remaps(specs: list[str]) -> list[tuple[Path, Path]]:
    remaps: list[tuple[Path, Path]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --path-remap {spec!r}; expected OLD=NEW")
        old, new = spec.split("=", 1)
        if not old or not new:
            raise ValueError(f"Invalid --path-remap {spec!r}; both prefixes are required")
        remaps.append((Path(old), Path(new)))
    return remaps


def remap_manifest_paths(rows: list[dict[str, str]],
                         remaps: list[tuple[Path, Path]]) -> int:
    changed = 0
    for row in rows:
        for column in ("real_path", "standard_path", "exchanged_path", "mask_path"):
            path = Path(row[column])
            for old, new in remaps:
                try:
                    relative = path.relative_to(old)
                except ValueError:
                    continue
                row[column] = str(new / relative)
                changed += 1
                break
    return changed


def read_manifest(path: Path, splits: set[str], limit: int | None,
                  remaps: list[tuple[Path, Path]] = ()) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = set(INPUT_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
        rows = [row for row in reader if row["split"] in splits]

    if limit is not None:
        selected = []
        counts = {split: 0 for split in splits}
        for row in rows:
            split = row["split"]
            if counts[split] < limit:
                selected.append(row)
                counts[split] += 1
        rows = selected

    if not rows:
        raise ValueError(f"No records found for requested splits: {sorted(splits)}")

    if remaps:
        changed = remap_manifest_paths(rows, remaps)
        print(f"Rebased {changed} manifest image/mask paths for this machine.")

    for row in rows:
        for column in ("real_path", "standard_path", "exchanged_path"):
            if not Path(row[column]).is_file():
                raise FileNotFoundError(f"Missing {column} for {row['record_name']}: {row[column]}")
        if not Path(row["mask_path"]).is_file():
            raise FileNotFoundError(f"Missing mask for {row['record_name']}: {row['mask_path']}")
    return rows


def build_model(model_path: Path, device: torch.device):
    if not TRUFOR_SOURCE.is_dir():
        raise FileNotFoundError(f"TruFor source folder not found: {TRUFOR_SOURCE}")
    if not model_path.is_file():
        raise FileNotFoundError(
            f"TruFor checkpoint not found: {model_path}\n"
            "Download the official weights and place trufor.pth.tar there."
        )
    sys.path.insert(0, str(TRUFOR_SOURCE))
    from config import _C as base_config  # imported from TruFor's test_docker/src
    from models.cmx.builder_np_conf import myEncoderDecoder

    cfg = base_config.clone()
    cfg.defrost()
    cfg.merge_from_file(str(TRUFOR_SOURCE / "trufor.yaml"))
    cfg.TEST.MODEL_FILE = str(model_path.resolve())
    cfg.freeze()

    checkpoint = torch.load(str(model_path), map_location=device, weights_only=False)
    if "state_dict" not in checkpoint:
        raise KeyError("Expected the official TruFor checkpoint to contain 'state_dict'.")
    model = myEncoderDecoder(cfg=cfg)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def predict(model, image_path: str, device: torch.device, save_noiseprint: bool = False):
    # Match the official test_docker preprocessing: RGB, float, divided by 256.
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(device=device, dtype=torch.float32).div_(256.0)

    pred_logits, confidence_logits, detection_logit, noiseprint = model(tensor)
    if detection_logit is None:
        raise RuntimeError("TruFor did not return an image-level detection score.")

    anomaly_map = torch.softmax(pred_logits, dim=1)[0, 1].cpu().numpy().astype(np.float32)
    confidence = None
    if confidence_logits is not None:
        confidence = torch.sigmoid(confidence_logits)[0, 0].cpu().numpy().astype(np.float32)
    score = float(torch.sigmoid(detection_logit).reshape(-1)[0].cpu())

    result = {
        "score": score,
        "map": anomaly_map,
        "confidence": confidence,
        "imgsize": (int(rgb.shape[0]), int(rgb.shape[1])),
    }
    if save_noiseprint and noiseprint is not None:
        result["noiseprint"] = noiseprint[0, 0].cpu().numpy().astype(np.float32)
    return result


def prediction_file(output_dir: Path, row: dict[str, str], variant: str) -> Path:
    safe_name = row["record_name"].replace(os.sep, "_")
    return output_dir / "maps" / row["split"] / row["dataset"] / f"{safe_name}__{variant}.npz"


def save_prediction(path: Path, result: dict, save_noiseprint: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "map": result["map"],
        "score": np.asarray(result["score"], dtype=np.float32),
        "imgsize": np.asarray(result["imgsize"], dtype=np.int32),
    }
    if result["confidence"] is not None:
        arrays["conf"] = result["confidence"]
    if save_noiseprint and "noiseprint" in result:
        arrays["np++"] = result["noiseprint"]
    np.savez_compressed(path, **arrays)


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    model_path = args.model_file.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "predictions.csv"
    if csv_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{csv_path} already exists. Choose a new --output-dir or pass --overwrite."
        )

    records = read_manifest(manifest_path, set(args.splits), args.limit_records,
                            parse_path_remaps(args.path_remap))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch environment has no CUDA device.")
    device = torch.device(
        "cuda:0" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    print(f"Using {device}; records: {len(records)}; splits: {', '.join(args.splits)}")
    model = build_model(model_path, device)

    # The original may be reused by several edit records. Infer it once, but
    # retain one paired row per manifest record in predictions.csv.
    real_score_cache: dict[str, float] = {}
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for index, row in enumerate(records, start=1):
            real_path = row["real_path"]
            if real_path not in real_score_cache:
                real_score_cache[real_path] = predict(model, real_path, device)["score"]

            saved_paths = {}
            scores = {}
            for variant, column in (("standard", "standard_path"), ("exchanged", "exchanged_path")):
                result = predict(model, row[column], device, args.save_noiseprint)
                out_path = prediction_file(output_dir, row, variant)
                save_prediction(out_path, result, args.save_noiseprint)
                saved_paths[variant] = str(out_path)
                scores[variant] = result["score"]

            writer.writerow({
                "split": row["split"],
                "dataset": row["dataset"],
                "source_key": row["source_key"],
                "record_name": row["record_name"],
                "real_path": real_path,
                "standard_path": row["standard_path"],
                "exchanged_path": row["exchanged_path"],
                "mask_path": row["mask_path"],
                "real_score": real_score_cache[real_path],
                "standard_score": scores["standard"],
                "exchanged_score": scores["exchanged"],
                "standard_prediction_path": saved_paths["standard"],
                "exchanged_prediction_path": saved_paths["exchanged"],
            })
            handle.flush()
            if index % 25 == 0 or index == len(records):
                print(f"Processed {index}/{len(records)} records", flush=True)

    print(f"Wrote paired scores to {csv_path}")
    print(f"Wrote edited-region maps under {output_dir / 'maps'}")


if __name__ == "__main__":
    main()
