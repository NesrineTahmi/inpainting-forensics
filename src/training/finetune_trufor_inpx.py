"""Fine-tune the released TruFor checkpoint on the INP-X training split.

This script trains jointly on clean originals, standard inpaintings, and
exchanged inpaintings. It uses only manifest rows marked ``train`` for gradient
updates and only ``validation`` rows for checkpoint selection. The test split
is never read by the training or validation loops.

Run from the project root, for example:

    python src/training/finetune_trufor_inpx.py \
        --manifest manifests/source_disjoint_split.csv \
        --model-file .local_models/trufor/trufor.pth.tar \
        --output-dir experiments/training/trufor_inpx_joint

The saved ``best.pth.tar`` is compatible with ``run_trufor_inpx.py``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRUFOR_SOURCE = PROJECT_ROOT / "models" / "trufor" / "test_docker" / "src"
MANIFEST_FIELDS = {
    "split", "dataset", "source_key", "record_name", "real_path",
    "standard_path", "exchanged_path", "mask_path",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--path-remap", action="append", default=[], metavar="OLD=NEW",
        help="Rewrite a manifest path prefix for the current machine; may be repeated",
    )
    parser.add_argument("--model-file", type=Path, required=True,
                        help="Released pretrained TruFor checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--validation-max-size", type=int, default=0,
                        help="Longest validation side; 0 keeps native resolution")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-power", type=float, default=0.9,
                        help="Polynomial LR decay exponent (official TruFor uses 0.9)")
    parser.add_argument("--dice-smooth", type=float, default=0.0,
                        help="Smoothing term in the localization Dice loss (official TruFor uses 0)")
    parser.add_argument("--paper-aug", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply TruFor's random scale + JPEG compression augmentations to training images")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="Freeze backbone/backbone_conf (official phase 3 also freezes loc_head)")
    parser.add_argument("--monitor", choices=("project", "paper_det_bacc"), default="project",
                        help="Checkpoint selection metric: mean of AUC/mask AP, or official detection balanced accuracy")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--limit-train-records", type=int, default=None,
                        help="Optional smoke-run limit; do not use for final results")
    parser.add_argument("--limit-validation-records", type=int, default=None,
                        help="Optional smoke-run limit; do not use for checkpoint selection")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error("--epochs and --patience must be positive")
    if args.patch_size < 64 or args.batch_size < 1 or args.grad_accum < 1:
        parser.error("patch size must be >=64; batch size and grad accumulation must be positive")
    if args.lr_power < 0 or args.dice_smooth < 0:
        parser.error("--lr-power and --dice-smooth must be non-negative")
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
        for field in ("real_path", "standard_path", "exchanged_path", "mask_path"):
            path = Path(row[field])
            for old, new in remaps:
                try:
                    relative = path.relative_to(old)
                except ValueError:
                    continue
                row[field] = str(new / relative)
                changed += 1
                break
    return changed


def read_manifest(path: Path, remaps: list[tuple[Path, Path]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = MANIFEST_FIELDS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        rows = list(reader)

    remapped = remap_manifest_paths(rows, remaps)
    if remaps:
        print(f"Rebased {remapped} manifest image/mask paths for this machine.")

    # Refuse accidental leakage before touching any data.
    source_splits: dict[str, set[str]] = {}
    for row in rows:
        source_splits.setdefault(row["source_key"], set()).add(row["split"])
    leaked = [key for key, splits in source_splits.items() if len(splits) > 1]
    if leaked:
        raise ValueError(f"Source leakage across manifest splits ({len(leaked)} keys); stop and fix the split")

    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "validation"]
    if not train_rows or not val_rows:
        raise ValueError("Manifest must contain non-empty train and validation splits")
    if not any(row["split"] == "test" for row in rows):
        raise ValueError("Manifest has no test split; expected the shared three-way source-disjoint manifest")

    # Validate all files that training and checkpoint selection will read.
    for row in train_rows + val_rows:
        for field in ("real_path", "standard_path", "exchanged_path", "mask_path"):
            if not Path(row[field]).is_file():
                raise FileNotFoundError(f"Missing {field} for {row['record_name']}: {row[field]}")

    # TruFor's localization and detection labels require both pristine and
    # manipulated pixels. Skip degenerate training masks (and refuse them in
    # validation, where average_precision_score would be undefined).
    def mask_is_valid(row: dict[str, str]) -> bool:
        with Image.open(row["mask_path"]) as im:
            mask = np.asarray(im.convert("L")) > 127
        return bool(mask.any()) and not bool(mask.all())

    usable_train = []
    for row in train_rows:
        if mask_is_valid(row):
            usable_train.append(row)
        else:
            print(f"Skipping degenerate train mask: {row['record_name']}")
    if not usable_train:
        raise ValueError("No train records with valid masks")
    for row in val_rows:
        if not mask_is_valid(row):
            raise ValueError(f"Degenerate validation mask: {row['record_name']}")
    return usable_train, val_rows


def make_samples(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Keep one clean example per source path, plus both edited variants."""
    samples: list[dict[str, Any]] = []
    seen_real: set[str] = set()
    for row in rows:
        real_path = row["real_path"]
        if real_path not in seen_real:
            samples.append({"image": real_path, "mask": None, "edited": False,
                            "dataset": row["dataset"], "record_name": row["record_name"]})
            seen_real.add(real_path)
        for field, variant in (("standard_path", "standard"), ("exchanged_path", "exchanged")):
            samples.append({"image": row[field], "mask": row["mask_path"], "edited": True,
                            "dataset": row["dataset"], "record_name": row["record_name"],
                            "variant": variant})
    return samples


def crop_origin(height: int, width: int, size: int, mask: np.ndarray | None) -> tuple[int, int]:
    """Sample a crop; for edited images, ensure it intersects the edit mask."""
    if mask is None or not mask.any():
        return random.randint(0, max(0, height - size)), random.randint(0, max(0, width - size))
    ys, xs = np.where(mask)
    cy, cx = int((ys.min() + ys.max()) / 2), int((xs.min() + xs.max()) / 2)
    # Sample an origin that keeps the mask center inside the crop.
    top_min, top_max = max(0, cy - size + 1), min(cy, max(0, height - size))
    left_min, left_max = max(0, cx - size + 1), min(cx, max(0, width - size))
    top = random.randint(top_min, max(top_min, top_max))
    left = random.randint(left_min, max(left_min, left_max))
    return top, left


def paper_augment(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply TruFor's published training augmentations (aug_res_comp.yaml).

    Random scale in [0.5, 1.5] with p=0.5 and JPEG compression with quality
    in [30, 100] with p=0.5, applied to the RGB image before cropping; the
    binary mask follows the scale transform with nearest-neighbor interpolation.
    """
    if random.random() < 0.5:
        scale = random.uniform(0.5, 1.5)
        h, w = rgb.shape[:2]
        out_w, out_h = max(1, round(w * scale)), max(1, round(h * scale))
        rgb = np.asarray(Image.fromarray(rgb).resize((out_w, out_h), Image.Resampling.BILINEAR))
        mask = np.asarray(Image.fromarray(mask).resize((out_w, out_h), Image.Resampling.NEAREST))
    if random.random() < 0.5:
        quality = random.randint(30, 100)
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            rgb = np.asarray(compressed.convert("RGB"), dtype=np.uint8)
    return rgb, mask


class InpaintingSamples(Dataset):
    def __init__(self, samples: list[dict[str, Any]], patch_size: int,
                 training: bool, paper_aug: bool = True):
        self.samples = samples
        self.patch_size = patch_size
        self.training = training
        self.paper_aug = paper_aug

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        with Image.open(sample["image"]) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        if sample["mask"] is None:
            mask = np.zeros((h, w), dtype=np.uint8)
        else:
            with Image.open(sample["mask"]) as image:
                mask = np.asarray(image.convert("L"), dtype=np.uint8)
            if mask.shape != (h, w):
                mask = np.asarray(
                    Image.fromarray(mask).resize((w, h), Image.Resampling.NEAREST),
                    dtype=np.uint8,
                )
            mask = (mask > 127).astype(np.uint8)

        if self.training and self.paper_aug:
            rgb, mask = paper_augment(rgb, mask)
            h, w = rgb.shape[:2]

        size = self.patch_size
        if h < size or w < size:
            pad_h, pad_w = max(0, size - h), max(0, size - w)
            rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)),
                         mode="constant", constant_values=127)
            # Ignore padded pixels in the localization loss.
            mask_pad = np.full((h + pad_h, w + pad_w), 255, dtype=np.uint8)
            mask_pad[:h, :w] = mask
            mask = mask_pad
            h, w = rgb.shape[:2]

        if self.training:
            top, left = crop_origin(h, w, size,
                                    (mask == 1) if sample["edited"] else None)
            rgb = rgb[top:top + size, left:left + size]
            mask = mask[top:top + size, left:left + size]
            if random.random() < 0.5:
                rgb, mask = np.flip(rgb, axis=1).copy(), np.flip(mask, axis=1).copy()
            if random.random() < 0.5:
                rgb, mask = np.flip(rgb, axis=0).copy(), np.flip(mask, axis=0).copy()
        else:
            # Full-image validation, resized consistently with nearest-neighbor masks.
            max_size = self.patch_size
            scale = min(1.0, max_size / max(h, w))
            if scale < 1.0:
                out_w, out_h = max(1, round(w * scale)), max(1, round(h * scale))
                rgb = np.asarray(Image.fromarray(rgb).resize((out_w, out_h), Image.Resampling.BILINEAR))
                mask = np.asarray(Image.fromarray(mask).resize((out_w, out_h), Image.Resampling.NEAREST))

        image_tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(256.0)
        # At this point mask pixels are encoded as 0/1; 255 marks ignored pad.
        # Do not threshold at 127 here or every foreground pixel becomes zero.
        target = torch.from_numpy((mask == 1).astype(np.int64))
        # Preserve ignored padding separately from the binary mask, including
        # clean original images whose mask starts as all zeros.
        target[torch.from_numpy(mask == 255)] = -1
        return image_tensor, target


def make_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    if not TRUFOR_SOURCE.is_dir():
        raise FileNotFoundError(f"TruFor source not found: {TRUFOR_SOURCE}")
    sys.path.insert(0, str(TRUFOR_SOURCE))
    from config import _C as base_config
    from models.cmx.builder_np_conf import myEncoderDecoder

    cfg = base_config.clone()
    cfg.defrost()
    cfg.merge_from_file(str(TRUFOR_SOURCE / "trufor.yaml"))
    cfg.MODEL.PRETRAINED = ""  # all official weights are loaded from the checkpoint below
    cfg.freeze()
    model = myEncoderDecoder(cfg=cfg)

    # Checkpoints are user-provided official weights; full pickle loading is needed
    # for older NumPy metadata in some releases.
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device)
    return model


def localization_loss(logits: torch.Tensor, target: torch.Tensor,
                      smooth: float = 0.0) -> torch.Tensor:
    """TruFor Eq. (2)/(3): weighted CE + foreground Dice, ignore_index=-1."""
    weights = torch.tensor([0.5, 2.5], device=logits.device, dtype=logits.dtype)
    ce = F.cross_entropy(logits, target, weight=weights, ignore_index=-1)
    probs = torch.softmax(logits, dim=1)[:, 1]
    valid = target != -1
    truth = (target == 1).to(probs.dtype)
    # Matches lib/core/criterion.py:DiceEntropyLoss with LOSS.SMOOTH=0.
    dims = (1, 2)
    intersection = (probs * truth * valid).sum(dims)
    denominator = ((probs.square() + truth.square()) * valid).sum(dims)
    dice = 1.0 - ((2.0 * intersection + smooth) /
                  (denominator + max(smooth, 1e-5))).mean()
    return 0.3 * ce + 0.7 * dice


def confidence_loss(logits: torch.Tensor, conf_logits: torch.Tensor,
                    target: torch.Tensor) -> torch.Tensor:
    """Port of lib/core/criterion_conf.py:MSE (TruFor Eq. (5)/(6)).

    Confidence should estimate the probability assigned to the correct class
    away from a narrow boundary.
    """
    gt = (target == 1).to(logits.dtype)
    valid_pixels = (target != -1).to(logits.dtype)
    gt = gt * valid_pixels
    k_erode, k_dilate = 15, 11
    interior = 1.0 - F.max_pool2d(1.0 - gt[:, None], k_erode, stride=1,
                                  padding=(k_erode - 1) // 2)[:, 0]
    exterior = 1.0 - F.max_pool2d(gt[:, None], k_dilate, stride=1,
                                  padding=(k_dilate - 1) // 2)[:, 0]
    probs = torch.softmax(logits, dim=1)
    target_conf = probs[:, 1] * interior + probs[:, 0] * exterior
    valid = (target != -1) & ((interior > 0) | (exterior > 0))
    pred_conf = torch.sigmoid(conf_logits[:, 0])
    if valid.any():
        return F.mse_loss(pred_conf[valid], target_conf[valid])
    return pred_conf.sum() * 0.0


def detection_loss(det_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Port of lib/core/criterion_det.py:CrossEntropy (TruFor Eq. (7))."""
    edited = (torch.count_nonzero(target * (target >= 0), dim=(-1, -2)) > 3).to(det_logits.dtype)
    weights = edited * (0.5 / 0.7) + (1.0 - edited) * (0.5 / 0.3)
    return F.binary_cross_entropy_with_logits(det_logits[:, 0], edited, weight=weights)


def batch_loss(model: torch.nn.Module, rgb: torch.Tensor, target: torch.Tensor,
               dice_smooth: float = 0.0) -> tuple[torch.Tensor, dict[str, float]]:
    logits, conf_logits, det_logits, _ = model(rgb)
    loc = localization_loss(logits, target, smooth=dice_smooth)
    conf = confidence_loss(logits, conf_logits, target)
    det = detection_loss(det_logits, target)
    # Official LOSSES weights: LOC 1.0 (ph2), CONF 1.0 + DET 0.5 (ph3).
    total = loc + conf + 0.5 * det
    return total, {"loc": float(loc.detach()), "conf": float(conf.detach()),
                   "det": float(det.detach())}


@torch.inference_mode()
def validate(model: torch.nn.Module, rows: list[dict[str, str]],
             device: torch.device, max_size: int,
             monitor: str = "project") -> dict[str, float]:
    model.eval()
    scores: dict[str, list[float]] = {"standard": [], "exchanged": []}
    labels: dict[str, list[int]] = {"standard": [], "exchanged": []}
    aps: dict[str, list[float]] = {"standard": [], "exchanged": []}
    original_cache: dict[str, float] = {}

    def infer(path: str) -> tuple[float, np.ndarray]:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        scale = 1.0 if max_size <= 0 else min(1.0, max_size / max(h, w))
        if scale < 1.0:
            out_w, out_h = max(1, round(w * scale)), max(1, round(h * scale))
            rgb = np.asarray(Image.fromarray(rgb).resize((out_w, out_h), Image.Resampling.BILINEAR))
        tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(device).float().div_(256.0)
        pred, _, det, _ = model(tensor)
        score = float(torch.sigmoid(det).reshape(-1)[0].cpu())
        probability = torch.softmax(pred, dim=1)[0, 1].float().cpu().numpy()
        return score, probability

    for index, row in enumerate(rows, 1):
        real_path = row["real_path"]
        if real_path not in original_cache:
            original_cache[real_path] = infer(real_path)[0]
        real_score = original_cache[real_path]
        with Image.open(row["mask_path"]) as image:
            mask = (np.asarray(image.convert("L"), dtype=np.uint8) > 127).astype(np.uint8)
        for variant, field in (("standard", "standard_path"), ("exchanged", "exchanged_path")):
            edit_score, probability = infer(row[field])
            # Keep each per-image AP on the same validation grid as the output map.
            target = np.asarray(
                Image.fromarray(mask).resize((probability.shape[1], probability.shape[0]),
                                             Image.Resampling.NEAREST), dtype=np.uint8,
            )
            aps[variant].append(float(average_precision_score(target.ravel(), probability.ravel())))
            scores[variant].extend((real_score, edit_score))
            labels[variant].extend((0, 1))
        if index % 200 == 0 or index == len(rows):
            print(f"Validation {index}/{len(rows)} records", flush=True)

    result: dict[str, float] = {}
    for variant in ("standard", "exchanged"):
        result[f"{variant}_auc"] = float(roc_auc_score(labels[variant], scores[variant]))
        result[f"{variant}_mask_ap"] = float(np.mean(aps[variant]))
        # Paper's detection checkpoint metric (balanced accuracy at 0.5).
        result[f"{variant}_det_bacc"] = float(balanced_accuracy_score(
            labels[variant], np.asarray(scores[variant]) >= 0.5))
    if monitor == "paper_det_bacc":
        result["monitor"] = float(np.mean([result[f"{v}_det_bacc"]
                                           for v in ("standard", "exchanged")]))
    else:
        result["monitor"] = float(np.mean([result[f"{v}_{m}"]
                                           for v in ("standard", "exchanged")
                                           for m in ("auc", "mask_ap")]))
    return result


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    epoch: int, metrics: dict[str, float], args: argparse.Namespace) -> None:
    torch.save({
        "epoch": epoch,
        "best_value": metrics["monitor"],
        "best_key": f"validation_{args.monitor}",
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "validation": metrics,
        "args": vars(args),
    }, path)


def main() -> None:
    args = parse_args()
    args.manifest = args.manifest.resolve()
    args.model_file = args.model_file.resolve()
    args.output_dir = args.output_dir.resolve()
    if not args.model_file.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {args.model_file}")
    seed_everything(args.seed)
    train_rows, val_rows = read_manifest(args.manifest, parse_path_remaps(args.path_remap))
    if args.limit_train_records:
        train_rows = train_rows[:args.limit_train_records]
    if args.limit_validation_records:
        val_rows = val_rows[:args.limit_validation_records]
    train_samples = make_samples(train_rows)
    train_data = InpaintingSamples(train_samples, args.patch_size, training=True,
                                   paper_aug=args.paper_aug)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; train records: {len(train_rows)}; train samples: {len(train_samples)}; "
          f"validation records: {len(val_rows)}")
    print("Training uses only train rows; checkpoint selection uses validation; test is untouched.")
    model = make_model(args.model_file, device)
    for name, parameter in model.named_parameters():
        frozen = name.startswith("dncnn.") or (
            args.freeze_backbone and (name.startswith("backbone.")
                                      or name.startswith("backbone_conf.")))
        parameter.requires_grad = not frozen

    backbone_params, head_params = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("backbone.") or name.startswith("backbone_conf."):
            backbone_params.append(parameter)
        else:
            head_params.append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.backbone_lr, "initial_lr": args.backbone_lr},
        {"params": head_params, "lr": args.head_lr, "initial_lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    global_step = 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()}, indent=2), encoding="utf-8")
    history_path = args.output_dir / "history.csv"
    fields = ["epoch", "lr", "train_loss", "loc_loss", "conf_loss", "det_loss",
              "standard_auc", "standard_mask_ap", "standard_det_bacc",
              "exchanged_auc", "exchanged_mask_ap", "exchanged_det_bacc", "monitor"]
    best_value, stale_epochs = -float("inf"), 0

    with history_path.open("w", newline="", encoding="utf-8") as history_file:
        writer = csv.DictWriter(history_file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            model.dncnn.eval()  # preserve the released Noiseprint++ weights
            optimizer.zero_grad(set_to_none=True)
            totals = {"loss": 0.0, "loc": 0.0, "conf": 0.0, "det": 0.0}
            for step, (rgb, target) in enumerate(train_loader, 1):
                rgb, target = rgb.to(device, non_blocking=True), target.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                    loss, parts = batch_loss(model, rgb, target, args.dice_smooth)
                scaler.scale(loss / args.grad_accum).backward()
                if step % args.grad_accum == 0 or step == len(train_loader):
                    # Polynomial decay to zero, as in lib/utils.py:adjust_learning_rate.
                    decay = max(0.0, 1.0 - global_step / max(1, total_steps)) ** args.lr_power
                    for group in optimizer.param_groups:
                        group["lr"] = group["initial_lr"] * decay
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                totals["loss"] += float(loss.detach())
                for key in ("loc", "conf", "det"):
                    totals[key] += parts[key]
                if step % 250 == 0 or step == len(train_loader):
                    print(f"Epoch {epoch}/{args.epochs}: train {step}/{len(train_loader)} "
                          f"loss={totals['loss'] / step:.4f}", flush=True)

            val_metrics = validate(model, val_rows, device, args.validation_max_size,
                                   args.monitor)
            count = max(1, len(train_loader))
            row = {
                "epoch": epoch,
                "lr": optimizer.param_groups[1]["lr"],
                "train_loss": totals["loss"] / count,
                "loc_loss": totals["loc"] / count,
                "conf_loss": totals["conf"] / count,
                "det_loss": totals["det"] / count,
                **val_metrics,
            }
            writer.writerow(row)
            history_file.flush()
            save_checkpoint(args.output_dir / "last.pth.tar", model, optimizer, epoch,
                            val_metrics, args)
            print("Epoch metrics: " + json.dumps(row), flush=True)
            if val_metrics["monitor"] > best_value:
                best_value = val_metrics["monitor"]
                stale_epochs = 0
                save_checkpoint(args.output_dir / "best.pth.tar", model, optimizer, epoch,
                                val_metrics, args)
                print(f"Saved new best checkpoint at epoch {epoch}: monitor={best_value:.5f}")
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    print(f"Early stopping after {stale_epochs} validation epochs without improvement.")
                    break

    print(f"Training complete. Best checkpoint: {args.output_dir / 'best.pth.tar'}")
    print("Next, run run_trufor_inpx.py on validation and test using best.pth.tar, "
          "then evaluate with evaluate_trufor_inpx.py.")


if __name__ == "__main__":
    main()
