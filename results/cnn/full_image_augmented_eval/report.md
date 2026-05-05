# OCR Evaluation Report

## Run

- **method**: `cnn`
- **model**: `full_image_augmented`
- **checkpoint**: `results/cnn/full_image_augmented/best.pt`
- **checkpoint_epoch**: `25`
- **dataset**: `dataset`
- **samples**: `62000`
- **device**: `mps`
- **architecture**: `full-image CNN with seven 52-class output heads`

## Overall Metrics

- Images evaluated: 62000
- Exact CAPTCHA accuracy: 72.76%
- Character accuracy: 84.89%
- Character error rate: 15.15%
- Mean edit distance: 1.060290
- Blank output rate: 0.00%

## Best Conditions

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| clean | 0 | 1000 | 98.00% | 99.70% | 0.30% |
| blur | 0 | 1000 | 98.00% | 99.70% | 0.30% |
| blur | 0.5 | 1000 | 98.00% | 99.70% | 0.30% |
| dilation | 0 | 1000 | 98.00% | 99.70% | 0.30% |
| erosion | 0 | 1000 | 98.00% | 99.70% | 0.30% |

## Worst Conditions

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| blur | 3 | 1000 | 0.00% | 2.29% | 97.71% |
| resize_degradation | 25 | 1000 | 0.00% | 5.49% | 94.53% |
| dilation | 3 | 1000 | 0.00% | 7.77% | 92.29% |
| threshold_error | 40 | 1000 | 0.00% | 10.77% | 89.36% |
| noise_background | 20 | 1000 | 0.00% | 19.71% | 80.59% |

## Condition Summary

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| clean | 0 | 1000 | 98.00% | 99.70% | 0.30% |
| blur | 0 | 1000 | 98.00% | 99.70% | 0.30% |
| blur | 0.5 | 1000 | 98.00% | 99.70% | 0.30% |
| blur | 1 | 1000 | 98.00% | 99.67% | 0.33% |
| blur | 1.5 | 1000 | 91.60% | 98.63% | 1.37% |
| blur | 2 | 1000 | 0.50% | 48.53% | 51.56% |
| blur | 3 | 1000 | 0.00% | 2.29% | 97.71% |
| dilation | 0 | 1000 | 98.00% | 99.70% | 0.30% |
| dilation | 1 | 1000 | 96.90% | 99.49% | 0.51% |
| dilation | 2 | 1000 | 2.50% | 59.93% | 40.11% |
| dilation | 3 | 1000 | 0.00% | 7.77% | 92.29% |
| erosion | 0 | 1000 | 98.00% | 99.70% | 0.30% |
| erosion | 1 | 1000 | 90.80% | 98.50% | 1.53% |
| erosion | 2 | 1000 | 65.90% | 93.87% | 6.14% |
| erosion | 3 | 1000 | 96.60% | 99.40% | 0.60% |
| noise_background | 0 | 1000 | 98.00% | 99.70% | 0.30% |
| noise_background | 1 | 1000 | 98.00% | 99.69% | 0.31% |
| noise_background | 2 | 1000 | 97.80% | 99.66% | 0.34% |
| noise_background | 5 | 1000 | 97.80% | 99.66% | 0.34% |
| noise_background | 10 | 1000 | 93.40% | 98.86% | 1.21% |
| noise_background | 15 | 1000 | 10.00% | 69.80% | 30.53% |
| noise_background | 20 | 1000 | 0.00% | 19.71% | 80.59% |
| noise_full | 0 | 1000 | 98.00% | 99.70% | 0.30% |
| noise_full | 1 | 1000 | 97.80% | 99.67% | 0.33% |
| noise_full | 2 | 1000 | 98.00% | 99.69% | 0.31% |
| noise_full | 5 | 1000 | 97.90% | 99.67% | 0.33% |
| noise_full | 10 | 1000 | 97.10% | 99.54% | 0.46% |
| noise_full | 15 | 1000 | 95.90% | 99.33% | 0.69% |
| noise_full | 20 | 1000 | 86.10% | 97.64% | 2.37% |
| occlusion_black | 0 | 1000 | 98.00% | 99.70% | 0.30% |
| occlusion_black | 5 | 1000 | 97.80% | 99.64% | 0.36% |
| occlusion_black | 10 | 1000 | 95.70% | 99.37% | 0.63% |
| occlusion_black | 15 | 1000 | 4.80% | 62.39% | 37.67% |
| occlusion_black | 20 | 1000 | 0.80% | 48.94% | 51.10% |
| occlusion_black | 30 | 1000 | 0.10% | 31.07% | 68.99% |
| occlusion_white | 0 | 1000 | 98.00% | 99.70% | 0.30% |
| occlusion_white | 5 | 1000 | 97.80% | 99.67% | 0.33% |
| occlusion_white | 10 | 1000 | 96.80% | 99.54% | 0.47% |
| occlusion_white | 15 | 1000 | 96.90% | 99.51% | 0.50% |
| occlusion_white | 20 | 1000 | 94.90% | 99.23% | 0.77% |
| occlusion_white | 30 | 1000 | 94.50% | 99.13% | 0.87% |
| pixel_loss | 0 | 1000 | 98.00% | 99.70% | 0.30% |
| pixel_loss | 5 | 1000 | 97.90% | 99.69% | 0.31% |
| pixel_loss | 10 | 1000 | 97.90% | 99.69% | 0.31% |
| pixel_loss | 15 | 1000 | 97.70% | 99.66% | 0.34% |
| pixel_loss | 20 | 1000 | 96.90% | 99.54% | 0.46% |
| pixel_loss | 30 | 1000 | 93.50% | 98.94% | 1.06% |
| pixel_loss | 40 | 1000 | 75.10% | 95.66% | 4.37% |
| resize_degradation | 25 | 1000 | 0.00% | 5.49% | 94.53% |
| resize_degradation | 35 | 1000 | 63.10% | 93.23% | 6.84% |
| resize_degradation | 50 | 1000 | 96.20% | 99.41% | 0.59% |
| resize_degradation | 75 | 1000 | 97.80% | 99.66% | 0.34% |
| resize_degradation | 100 | 1000 | 98.00% | 99.70% | 0.30% |
| threshold_error | -40 | 1000 | 7.50% | 57.56% | 42.70% |
| threshold_error | -30 | 1000 | 56.30% | 89.56% | 10.54% |
| threshold_error | -20 | 1000 | 90.10% | 98.40% | 1.60% |
| threshold_error | -10 | 1000 | 91.80% | 98.70% | 1.30% |
| threshold_error | 0 | 1000 | 92.20% | 98.71% | 1.29% |
| threshold_error | 10 | 1000 | 81.30% | 96.76% | 3.24% |
| threshold_error | 20 | 1000 | 5.00% | 65.31% | 34.83% |
| threshold_error | 30 | 1000 | 0.00% | 30.13% | 70.14% |
| threshold_error | 40 | 1000 | 0.00% | 10.77% | 89.36% |

## Most Common Character Confusions

| target_char | predicted_char | operation | count | degradation | intensity |
| --- | --- | --- | --- | --- | --- |
| V | M | substitution | 150 | occlusion_black | 30 |
| V | M | substitution | 145 | blur | 3 |
| W | M | substitution | 141 | occlusion_black | 30 |
| a | M | substitution | 133 | blur | 3 |
| W | M | substitution | 132 | blur | 3 |
| J | M | substitution | 130 | blur | 3 |
| V | M | substitution | 130 | occlusion_black | 20 |
| X | M | substitution | 129 | resize_degradation | 25 |
| m | M | substitution | 126 | resize_degradation | 25 |
| v | M | substitution | 125 | blur | 3 |
| Q | M | substitution | 125 | resize_degradation | 25 |
| W | M | substitution | 125 | resize_degradation | 25 |
| Q | M | substitution | 124 | blur | 3 |
| e | M | substitution | 124 | blur | 3 |
| A | M | substitution | 122 | blur | 3 |

## Interpretation Notes

- Exact-match accuracy measures full CAPTCHA success and is the strictest metric.
- Character accuracy shows partial recognizer robustness when only some positions fail.
- Substitution-heavy failures suggest visual similarity problems; deletion-heavy failures suggest lost strokes or segmentation failure; insertion-heavy failures suggest background artifacts being read as text.
- The same prediction schema can be emitted by the later CNN pipeline for direct comparison by degradation and intensity.
