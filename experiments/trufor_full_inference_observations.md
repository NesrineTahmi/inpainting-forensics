# TruFor on INP-X: full inference observations

**Status:** Full inference and first-pass detection/localization metrics complete.  
**Run date:** 2026-12-24  
**Prediction file:** `experiments/results/trufor_full/predictions.csv`  
**Splits:** validation and test

## Run completeness

The supplied `predictions.csv` contains 2,088 records plus its header: 1,024 validation records and 1,064 test records. The per-image evaluation file contains 4,176 rows: one standard and one exchanged map for every record. All 4,176 prediction paths are unique, and the supplied metric rows contain values for every map.

## Image-level score observations

### What the score means

TruFor's detection head returns a raw logit, `z`. The runner converts it to a score with the sigmoid function:

`score = sigmoid(z) = 1 / (1 + exp(-z))`

The score ranges from 0 to 1. Higher values mean the model leans more toward classifying the whole image as manipulated. It is a probability-like model score, not necessarily a calibrated real-world probability: for example, 0.8 should not be read as a verified 80% chance of manipulation. This image-level score is separate from TruFor's pixel-level localization map.

For each record, compare the edited image's image-level score with the score for its paired original. “Exchanged score > original” means TruFor assigned the exchanged image a higher whole-image manipulation score than its paired original; “standard score > original” means the same for the standard edit. The following percentages are simple paired comparisons, not thresholded accuracy or a standard benchmark metric.

| Split | Records | Mean original score | Mean standard score | Mean exchanged score | Standard > original | Exchanged > original |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 1,024 | 0.2406 | 0.2197 | 0.7561 | 442/1,024 (43.2%) | 933/1,024 (91.1%) |
| Test | 1,064 | 0.2470 | 0.2192 | 0.7598 | 454/1,064 (42.7%) | 976/1,064 (91.7%) |

The exchanged-score medians are 0.9957 on validation and 0.9950 on test. In this run, exchanged-image scores are higher than their paired original scores much more often than standard-image scores are.

### Image-level detection metrics

The following metrics were calculated from the supplied full `predictions.csv`, using a paired-record construction: each record contributes its original as label 0 and its selected edited variant as label 1. An original that has multiple edit records therefore appears repeatedly. The fixed operating point uses score threshold 0.5. The selected operating point chooses a classification threshold from 0.05 through 0.95 in increments of 0.05 to maximize validation F1, then applies it to test.

| Variant | Test ROC-AUC | Test accuracy at 0.5 | Precision at 0.5 | Recall at 0.5 | F1 at 0.5 | Validation-selected threshold | Test F1 at selected threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 0.4624 | 0.4873 | 0.4308 | 0.0789 | 0.1334 | 0.05* | 0.6481 |
| Exchanged | 0.8380 | 0.8200 | 0.8771 | 0.7444 | 0.8053 | 0.75 | 0.8043 |

\* The standard threshold is the lowest value in the search grid, so it is a boundary result rather than a well-established operating point. The standard ROC-AUC below 0.5 also shows that standard edits tend to receive lower manipulation scores than their paired originals. Exchanged edits rank substantially better. These are image-level results only; they do not measure localization quality.

Test ROC-AUC by dataset is also uneven:

| Dataset | Standard ROC-AUC | Exchanged ROC-AUC |
| --- | ---: | ---: |
| CelebAHQ | 0.5326 | 1.0000 |
| CityScapes | 0.6125 | 0.7396 |
| OpenImages | 0.3554 | 0.9411 |
| SUN_RGBD | 0.3735 | 0.9833 |

At the globally selected exchanged threshold of 0.75, CityScapes test F1 is 0.2411 despite ROC-AUC 0.7396. This indicates the ranking is useful but the selected score threshold transfers poorly to that dataset.

## Localization results

Localization is evaluated only on edited images by comparing each predicted map with its INP-X mask. Mask average precision (AP) is averaged per image and does not use a binary mask threshold. IoU is computed after thresholding the map. The validation-selected threshold was 0.30 for both variants, the lowest value in the tested mask-threshold grid (0.30, 0.50, 0.70).

| Variant | Test mIoU at 0.30 | Test mIoU at 0.50 | Test mask AP | Test interior IoU at 0.30 | Test ring IoU at 0.30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 0.1403 | 0.1199 | 0.2974 | 0.3052 | 0.2563 |
| Exchanged | 0.6960 | 0.6892 | 0.8383 | 0.8409 | 0.7553 |

The exchanged maps localize edits substantially better than the standard maps in this test set. The low standard mIoU and AP indicate weak localization. The best tested IoU threshold is at the grid boundary, so it is not established as the true optimum; a finer threshold search below 0.30 on validation would be needed before choosing a deployment threshold.

### Test results by dataset at the validation-selected mask threshold (0.30)

| Dataset | Standard mIoU | Standard AP | Exchanged mIoU | Exchanged AP |
| --- | ---: | ---: | ---: | ---: |
| CelebAHQ | 0.1529 | 0.2919 | 0.8823 | 0.9746 |
| CityScapes | 0.1624 | 0.3471 | 0.3821 | 0.5762 |
| OpenImages | 0.1637 | 0.4444 | 0.7914 | 0.9477 |
| SUN_RGBD | 0.1144 | 0.2167 | 0.8232 | 0.9396 |

Exchanged localization is strongest on CelebAHQ, OpenImages, and SUN_RGBD, and notably weaker on CityScapes. This dataset variation should stay visible in any overall result.

### Qualitative sanity check

Reviewed 14 test figures selected from the lowest- and highest-mask-AP records for each dataset and edit variant. High-AP examples generally show TruFor activation overlapping the mask, which supports the map/mask alignment and foreground polarity. Low-AP examples show visible misses and false activations; for example, the CityScapes record `aachen_000047_000019_instance049` has a small mask at the right edge while the strongest map activations occur elsewhere. This is consistent with the low per-image metrics. The spot check found no repeated map/mask offset, but it is not an exhaustive visual review.

## Interpretation and limits

The image-level results show a strong exchanged-versus-standard difference. The exchanged variant has good overall detection ranking and localization in three of the four datasets. The standard variant is weak on both tasks overall. Dataset variation is substantial, particularly for CityScapes exchanged localization and standard-image detection. Repeated original images mean record-wise classification comparisons are not all independent. The standard detection threshold (0.05) and both mask thresholds (0.30) hit the lower edge of their search grids, so report fixed-threshold metrics alongside them and avoid presenting those values as proven optima. The exchanged detection threshold of 0.75 is an interior grid value.

## Next evaluation work

This project reports image-level ROC-AUC and accuracy/precision/recall/F1 at a fixed classification threshold. For edited images, it reports macro mean IoU at fixed mask thresholds, per-image mask average precision, and interior/ring IoU diagnostics. Threshold sensitivity is evaluated on a grid, with thresholds selected on validation and applied to test. Image-level metrics above were calculated from the supplied prediction CSV. The evaluator in `src/evaluation/evaluate_trufor_inpx.py` applies this project-defined protocol using the predefined source-disjoint validation/test split.

1. Review representative map/mask overlays, especially CityScapes and standard edits.
2. If selecting an operating point, refine the threshold grid below 0.30 using validation only, then apply the chosen threshold to test.
3. Preserve standard and exchanged results separately and include per-dataset results.
