# Recognition Evaluation Report

## Run

- **method**: `cnn`
- **model**: `full_image_augmented`
- **checkpoint**: `results/cnn/full_image_augmented/best.pt`
- **checkpoint_epoch**: `23`
- **dataset**: `dataset`
- **samples**: `62000`
- **device**: `mps`
- **architecture**: `full-image CNN with seven 51-class output heads`

## Overall Metrics

- Images evaluated: 62000
- Exact CAPTCHA accuracy: 75.79%
- Character accuracy: 87.10%
- Character error rate: 12.95%
- Mean edit distance: 0.906274
- Blank output rate: 0.00%

## Best Conditions

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| clean | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| blur | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| dilation | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| erosion | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| noise_background | 0 | 1000 | 98.80% | 99.83% | 0.19% |

## Worst Conditions

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| blur | 3 | 1000 | 0.00% | 6.41% | 93.61% |
| threshold_error | 40 | 1000 | 0.00% | 12.67% | 87.49% |
| noise_background | 20 | 1000 | 0.00% | 18.00% | 82.30% |
| dilation | 3 | 1000 | 0.00% | 20.26% | 79.83% |
| occlusion_black | 30 | 1000 | 0.00% | 32.63% | 67.50% |

## Condition Summary

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| clean | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| blur | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| blur | 0.5 | 1000 | 98.70% | 99.81% | 0.20% |
| blur | 1 | 1000 | 98.40% | 99.77% | 0.24% |
| blur | 1.5 | 1000 | 97.60% | 99.64% | 0.37% |
| blur | 2 | 1000 | 36.20% | 86.54% | 13.53% |
| blur | 3 | 1000 | 0.00% | 6.41% | 93.61% |
| dilation | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| dilation | 1 | 1000 | 98.20% | 99.73% | 0.29% |
| dilation | 2 | 1000 | 21.50% | 78.56% | 21.49% |
| dilation | 3 | 1000 | 0.00% | 20.26% | 79.83% |
| erosion | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| erosion | 1 | 1000 | 97.80% | 99.64% | 0.37% |
| erosion | 2 | 1000 | 85.20% | 97.51% | 2.51% |
| erosion | 3 | 1000 | 97.40% | 99.56% | 0.46% |
| noise_background | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| noise_background | 1 | 1000 | 98.70% | 99.80% | 0.21% |
| noise_background | 2 | 1000 | 98.30% | 99.76% | 0.26% |
| noise_background | 5 | 1000 | 97.80% | 99.67% | 0.34% |
| noise_background | 10 | 1000 | 93.20% | 98.80% | 1.24% |
| noise_background | 15 | 1000 | 3.10% | 62.13% | 38.07% |
| noise_background | 20 | 1000 | 0.00% | 18.00% | 82.30% |
| noise_full | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| noise_full | 1 | 1000 | 98.50% | 99.79% | 0.23% |
| noise_full | 2 | 1000 | 98.50% | 99.77% | 0.24% |
| noise_full | 5 | 1000 | 98.50% | 99.79% | 0.23% |
| noise_full | 10 | 1000 | 97.50% | 99.63% | 0.39% |
| noise_full | 15 | 1000 | 96.80% | 99.46% | 0.59% |
| noise_full | 20 | 1000 | 85.20% | 97.47% | 2.54% |
| occlusion_black | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| occlusion_black | 5 | 1000 | 98.30% | 99.76% | 0.26% |
| occlusion_black | 10 | 1000 | 97.80% | 99.67% | 0.34% |
| occlusion_black | 15 | 1000 | 3.60% | 61.16% | 38.86% |
| occlusion_black | 20 | 1000 | 1.10% | 50.31% | 49.73% |
| occlusion_black | 30 | 1000 | 0.00% | 32.63% | 67.50% |
| occlusion_white | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| occlusion_white | 5 | 1000 | 98.50% | 99.79% | 0.23% |
| occlusion_white | 10 | 1000 | 98.70% | 99.80% | 0.21% |
| occlusion_white | 15 | 1000 | 97.80% | 99.63% | 0.39% |
| occlusion_white | 20 | 1000 | 97.40% | 99.60% | 0.41% |
| occlusion_white | 30 | 1000 | 97.00% | 99.51% | 0.50% |
| pixel_loss | 0 | 1000 | 98.80% | 99.83% | 0.19% |
| pixel_loss | 5 | 1000 | 98.50% | 99.79% | 0.23% |
| pixel_loss | 10 | 1000 | 98.20% | 99.74% | 0.27% |
| pixel_loss | 15 | 1000 | 98.40% | 99.77% | 0.24% |
| pixel_loss | 20 | 1000 | 98.20% | 99.74% | 0.27% |
| pixel_loss | 30 | 1000 | 97.00% | 99.47% | 0.54% |
| pixel_loss | 40 | 1000 | 88.70% | 98.14% | 1.86% |
| resize_degradation | 25 | 1000 | 0.20% | 37.87% | 62.20% |
| resize_degradation | 35 | 1000 | 89.70% | 98.30% | 1.71% |
| resize_degradation | 50 | 1000 | 98.40% | 99.77% | 0.24% |
| resize_degradation | 75 | 1000 | 98.50% | 99.79% | 0.23% |
| resize_degradation | 100 | 1000 | 98.80% | 99.83% | 0.19% |
| threshold_error | -40 | 1000 | 8.20% | 58.89% | 41.39% |
| threshold_error | -30 | 1000 | 63.00% | 91.43% | 8.71% |
| threshold_error | -20 | 1000 | 97.60% | 99.66% | 0.36% |
| threshold_error | -10 | 1000 | 97.80% | 99.69% | 0.33% |
| threshold_error | 0 | 1000 | 97.70% | 99.63% | 0.37% |
| threshold_error | 10 | 1000 | 86.00% | 97.73% | 2.27% |
| threshold_error | 20 | 1000 | 7.60% | 70.56% | 29.63% |
| threshold_error | 30 | 1000 | 0.00% | 35.71% | 64.53% |
| threshold_error | 40 | 1000 | 0.00% | 12.67% | 87.49% |

## Most Common Character Confusions

| target_char | predicted_char | operation | count | degradation | intensity |
| --- | --- | --- | --- | --- | --- |
| W | M | substitution | 147 | occlusion_black | 30 |
| w | M | substitution | 142 | occlusion_black | 30 |
| v | M | substitution | 129 | occlusion_black | 30 |
| Y | M | substitution | 126 | occlusion_black | 30 |
| D | M | substitution | 122 | blur | 3 |
| w | M | substitution | 120 | occlusion_black | 20 |
| A | M | substitution | 114 | blur | 3 |
| X | M | substitution | 110 | resize_degradation | 25 |
| h | M | substitution | 105 | blur | 3 |
| X | M | substitution | 105 | occlusion_black | 30 |
| C | M | substitution | 102 | blur | 3 |
| Y | M | substitution | 102 | occlusion_black | 20 |
| V | M | substitution | 101 | occlusion_black | 30 |
| N | M | substitution | 100 | dilation | 3 |
| J | U | substitution | 99 | resize_degradation | 25 |

## Interpretation Notes

- Exact-match accuracy measures full CAPTCHA success and is the strictest metric.
- Character accuracy shows partial recognizer robustness when only some positions fail.
- Substitution-heavy failures suggest visual similarity problems; deletion-heavy failures suggest lost strokes or segmentation failure; insertion-heavy failures suggest background artifacts being read as text.
- The same prediction schema can be emitted by the later CNN pipeline for direct comparison by degradation and intensity.
