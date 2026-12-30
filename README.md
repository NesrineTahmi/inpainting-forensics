# Detection and Localization of AI-Inpainted Images

Research project evaluating whether forensic detectors can detect and localize AI-inpainted regions after global reconstruction traces are removed with Inpainting Exchange (INP-X).

## Research question

Can a localization-aware detector identify AI-inpainted regions when global VAE reconstruction fingerprints are removed?

## Current status and headline result

TruFor was evaluated as a pretrained baseline and then fine-tuned on the source-disjoint INP-X training split using the official losses and augmentations, with the best checkpoint selected on validation and the test split untouched.

Contrary to the shortcut detectors studied in the INP-X paper (which collapse toward chance on exchanged edits), **TruFor performs better on exchanged than on standard inpainting**, consistent with its Noiseprint++ camera-noise cue being restored by exchange. On held-out test:

| Variant | Model | Detection AUC | Tuned detection bacc | Mask AP | mIoU@0.30 |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | Pretrained | 0.462 | 0.493 | 0.297 | 0.140 |
| Standard | Fine-tuned | 0.457 | 0.627 | 0.564 | 0.357 |
| Exchanged | Pretrained | 0.838 | 0.829 | 0.838 | 0.696 |
| Exchanged | Fine-tuned | 0.885 | 0.906 | 0.940 | 0.824 |

Fine-tuning nearly doubles standard-image localization and narrows the standard/exchanged mask-AP gap from 0.541 to 0.376. Standard whole-image ranking remains near chance; the adapted score distribution is shifted upward, so detection thresholds must be calibrated on validation (~0.92 instead of 0.5). Small edits and CityScapes remain the weak cases, and unseen-inpainter / post-processing robustness is not yet tested. See `reports/trufor_inpx_report.tex` for the full analysis.

## Project contents

- `docs/`: project proposal, INP-X paper, and TruFor paper.
- `data/`: local INP-X benchmark files (not tracked by Git). See `data/README.md`.
- `manifests/`: generated pairing manifest, pairing audit, and source-disjoint split (large CSVs not tracked by Git).
- `src/data/`: manifest creation and dataset-pair validation helpers.
- `src/training/finetune_trufor_inpx.py`: paper-aligned TruFor fine-tuning with validation checkpoint selection.
- `src/evaluation/run_trufor_inpx.py`: TruFor inference, saving paired scores and per-image NPZ maps/confidence maps.
- `src/evaluation/evaluate_trufor_inpx.py`: project detection and localization metrics (validation-only threshold selection). Note: this full-mask AP/IoU protocol intentionally differs from official TruFor `metrics.py` (boundary-F1 / max-polarity); see the module docstring.
- `src/visualization/visualize_trufor_inpx.py`: paired standard/exchanged overlay figures.
- `scripts/analyze_finetuned_inpx.py`: validation-only threshold refinement, confidence reliability, and dataset/mask-size breakdowns.
- `models/`: TruFor submodule and official training/inference reference code.
- `configs/`, `experiments/`, `reports/`: configurations, experiment outputs (gitignored), and the technical report.

## Dataset setup

The local dataset is expected at `data/inpainting_exchange/`, with `train-data/` and `test-data/` splits covering CelebA-HQ, CityScapes, OpenImages, and SUN-RGBD, and three inpainters (Kandinsky 2.2, OpenJourney, Stable Diffusion v1.4). The image data is not included in this Git repository.

The source-disjoint split (`manifests/source_disjoint_split.csv`) contains 6,823 records: 4,735 train, 1,024 validation, and 1,064 test, with no `source_key` overlap between partitions. Validation and test give 2,088 evaluated records (4,176 edited-image maps).

## Data utilities

Run commands from the repository root:

```bash
python scripts/inspect_data.py data
python src/data/build_manifest.py data/inpainting_exchange
python src/data/validate_pairs.py
python src/data/audit_dataset.py
```

Filename-based matching can leave image/original/mask pairs unresolved; review `manifests/data_validation_report.md` before localization evaluation.

## Training and evaluation

Commands below assume the released checkpoint at `.local_models/trufor/trufor.pth.tar`. When running on Lightning AI, add `--path-remap /home/nesrine/inpx/data/inpainting_exchange=/teamspace/lightning_storage/inpainting_exchange` to the training and inference commands so manifest paths resolve in the Studio.

Fine-tune on the training split (validation only for checkpoint selection; never evaluate on test during training):

```bash
python src/training/finetune_trufor_inpx.py \
  --manifest manifests/source_disjoint_split.csv \
  --model-file .local_models/trufor/trufor.pth.tar \
  --output-dir experiments/results/trufor_inpx_finetuned/run
```

Run inference with either the released or fine-tuned checkpoint:

```bash
python src/evaluation/run_trufor_inpx.py \
  --manifest manifests/source_disjoint_split.csv \
  --model-file .local_models/trufor/trufor.pth.tar \
  --splits validation test \
  --output-dir experiments/results/trufor_full
```

Evaluate saved predictions and masks:

```bash
python src/evaluation/evaluate_trufor_inpx.py \
  --predictions experiments/results/trufor_full/predictions.csv \
  --output-dir experiments/results/trufor_full/metrics
```

Refined threshold calibration, confidence reliability, dataset and mask-size analyses, plus overlays for the transferred fine-tuned run:

```bash
python scripts/analyze_finetuned_inpx.py \
  --predictions experiments/results/trufor_inpx_finetuned/predictions_local.csv \
  --metrics experiments/results/trufor_inpx_finetuned/metrics_local_check/per_image_metrics.csv \
  --output-dir experiments/results/trufor_inpx_finetuned/analysis

python src/visualization/visualize_trufor_inpx.py \
  --predictions experiments/results/trufor_inpx_finetuned/predictions_local.csv \
  --per-image experiments/results/trufor_inpx_finetuned/metrics_local_check/per_image_metrics.csv \
  --output-dir experiments/results/trufor_inpx_finetuned/sanity_overlays --split test
```

The fine-tuned predictions, maps, and metrics are available locally in `experiments/results/trufor_inpx_finetuned/`; the fine-tuned `best.pth.tar` itself remains in the Lightning AI Studio.

