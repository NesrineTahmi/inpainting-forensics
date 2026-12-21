# Detection and Localization of AI-Inpainted Images

Research project evaluating whether forensic detectors can detect and localize AI-inpainted regions after global reconstruction traces are removed with Inpainting Exchange (INP-X).

## Research question

Can a localization-aware detector identify AI-inpainted regions when global VAE reconstruction fingerprints are removed?

## Project contents

- `docs/`: project proposal and INP-X paper.
- `data/`: local INP-X benchmark files (not tracked by Git).
- `src/data/`: manifest creation and dataset-pair validation helpers.
- `src/evaluation/`: detection and localization metric code (to be added).
- `src/visualization/`: prediction-map visualization code (to be added).
- `models/`: locations for TruFor and DiffusionPrint code or submodules.
- `configs/`: experiment configurations.
- `manifests/`: generated image/mask pairing manifest.
- `experiments/` and `reports/`: experiment notes, results, tables, and figures.

## Dataset setup

The local dataset is expected at `data/inpainting_exchange/`, with `train-data/` and `test-data/` splits. See [`data/README.md`](data/README.md) for the directory layout and handling notes. The image data is not included in this Git repository.

## Current data utilities

Run commands from the repository root:

```bash
python scripts/inspect_data.py data
python src/data/build_manifest.py data/inpainting_exchange
python src/data/validate_pairs.py
python src/data/audit_dataset.py
```

The manifest builder uses filename-based matching. The audit writes a per-record eligibility file at `manifests/inp_x_pairing_audit.csv` and a summary at `manifests/data_validation_report.md`. Review pairings before localization evaluation.

## Planned detector evaluation

1. Establish TruFor as the pretrained baseline.
2. Evaluate the DiffusionPrint-enhanced TruFor configuration.
3. Compare real, standard-inpainted, and INP-X examples.
4. Report image-level detection metrics separately from mask-localization metrics.
5. Analyze mask size, held-out inpainters, and post-processing robustness.

Record checkpoints, code versions, preprocessing, and thresholds for every experiment. Do not commit model weights, generated predictions, or the full dataset.
