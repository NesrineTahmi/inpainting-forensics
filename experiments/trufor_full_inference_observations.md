# TruFor on INP-X: full inference observations

**Status:** Preliminary inference summary; localization and benchmark metrics are pending.  
**Run date:** 2026-12-24  
**Prediction file:** `experiments/results/trufor_full/predictions.csv`  
**Splits:** validation and test

## Run completeness

The supplied `predictions.csv` contains 2,088 records plus its header: 1,024 validation records and 1,064 test records. It contains paths to the source images, masks, and the standard/exchanged prediction maps. The prediction map files themselves have not yet been audited in this note.

## Image-level score observations

For each record, compare TruFor's image-level score for the edited image with the score for its paired original. The following percentages are simple paired comparisons, not thresholded accuracy or a standard benchmark metric.

| Split | Records | Mean original score | Mean standard score | Mean exchanged score | Standard > original | Exchanged > original |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 1,024 | 0.2406 | 0.2197 | 0.7561 | 442/1,024 (43.2%) | 933/1,024 (91.1%) |
| Test | 1,064 | 0.2470 | 0.2192 | 0.7598 | 454/1,064 (42.7%) | 976/1,064 (91.7%) |

The exchanged-score medians are 0.9957 on validation and 0.9950 on test. In this run, exchanged-image scores are higher than their paired original scores much more often than standard-image scores are.

## Interpretation and limits

This is an image-level score pattern worth following up. It does not establish final detection performance: no benchmark metric or decision threshold has been applied, and the repeated original images mean these record-wise comparisons are not all independent. This analysis also says nothing about pixel-level localization quality because the saved maps have not yet been evaluated against the INP-X masks.

## Next evaluation work

1. Verify the prediction CSV and all referenced map files are complete.
2. Confirm the mask encoding, map/mask spatial alignment, and the metric protocol used for teammate comparisons.
3. Evaluate standard and exchanged localization maps against masks separately.
4. Compute the agreed image-level detection metrics, using validation for any threshold selection and test only for final reporting.
