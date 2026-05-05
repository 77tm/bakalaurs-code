# OCR Evaluation Report

## Run

- **method**: `cnn`
- **model**: `full_image_clean`
- **checkpoint**: `results/cnn/full_image_clean/best.pt`
- **checkpoint_epoch**: `14`
- **dataset**: `dataset`
- **samples**: `62000`
- **device**: `mps`
- **architecture**: `full-image CNN with seven 52-class output heads`

## Overall Metrics

- Images evaluated: 62000
- Exact CAPTCHA accuracy: 18.04%
- Character accuracy: 36.42%
- Character error rate: 63.65%
- Mean edit distance: 4.455532
- Blank output rate: 0.00%

## Best Conditions

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| clean | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| blur | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| dilation | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| erosion | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| noise_background | 0 | 1000 | 97.20% | 99.59% | 0.41% |

## Worst Conditions

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| noise_background | 20 | 1000 | 0.00% | 2.24% | 97.83% |
| dilation | 3 | 1000 | 0.00% | 2.34% | 97.66% |
| noise_full | 15 | 1000 | 0.00% | 2.46% | 97.64% |
| noise_background | 5 | 1000 | 0.00% | 2.40% | 97.63% |
| noise_background | 15 | 1000 | 0.00% | 2.49% | 97.63% |

## Condition Summary

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| clean | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| blur | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| blur | 0.5 | 1000 | 3.10% | 62.26% | 37.79% |
| blur | 1 | 1000 | 0.00% | 5.64% | 94.36% |
| blur | 1.5 | 1000 | 0.00% | 3.50% | 96.50% |
| blur | 2 | 1000 | 0.00% | 3.23% | 96.77% |
| blur | 3 | 1000 | 0.00% | 3.09% | 96.91% |
| dilation | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| dilation | 1 | 1000 | 0.00% | 15.69% | 84.37% |
| dilation | 2 | 1000 | 0.00% | 3.80% | 96.21% |
| dilation | 3 | 1000 | 0.00% | 2.34% | 97.66% |
| erosion | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| erosion | 1 | 1000 | 0.00% | 21.76% | 78.29% |
| erosion | 2 | 1000 | 0.00% | 10.96% | 89.06% |
| erosion | 3 | 1000 | 0.00% | 4.91% | 95.13% |
| noise_background | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| noise_background | 1 | 1000 | 0.00% | 5.29% | 94.83% |
| noise_background | 2 | 1000 | 0.00% | 2.77% | 97.26% |
| noise_background | 5 | 1000 | 0.00% | 2.40% | 97.63% |
| noise_background | 10 | 1000 | 0.00% | 2.64% | 97.44% |
| noise_background | 15 | 1000 | 0.00% | 2.49% | 97.63% |
| noise_background | 20 | 1000 | 0.00% | 2.24% | 97.83% |
| noise_full | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| noise_full | 1 | 1000 | 0.00% | 17.74% | 82.77% |
| noise_full | 2 | 1000 | 0.00% | 5.31% | 94.77% |
| noise_full | 5 | 1000 | 0.00% | 2.67% | 97.37% |
| noise_full | 10 | 1000 | 0.00% | 2.51% | 97.53% |
| noise_full | 15 | 1000 | 0.00% | 2.46% | 97.64% |
| noise_full | 20 | 1000 | 0.00% | 2.66% | 97.40% |
| occlusion_black | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| occlusion_black | 5 | 1000 | 1.30% | 45.70% | 54.41% |
| occlusion_black | 10 | 1000 | 0.00% | 17.96% | 82.11% |
| occlusion_black | 15 | 1000 | 0.00% | 38.19% | 61.89% |
| occlusion_black | 20 | 1000 | 0.20% | 28.04% | 72.01% |
| occlusion_black | 30 | 1000 | 0.00% | 17.43% | 82.61% |
| occlusion_white | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| occlusion_white | 5 | 1000 | 49.30% | 90.29% | 9.81% |
| occlusion_white | 10 | 1000 | 10.80% | 72.19% | 27.96% |
| occlusion_white | 15 | 1000 | 8.80% | 69.21% | 30.94% |
| occlusion_white | 20 | 1000 | 1.90% | 54.70% | 45.41% |
| occlusion_white | 30 | 1000 | 0.00% | 25.21% | 74.89% |
| pixel_loss | 0 | 1000 | 97.20% | 99.59% | 0.41% |
| pixel_loss | 5 | 1000 | 57.10% | 92.07% | 7.93% |
| pixel_loss | 10 | 1000 | 6.80% | 69.40% | 30.64% |
| pixel_loss | 15 | 1000 | 0.80% | 51.97% | 48.13% |
| pixel_loss | 20 | 1000 | 0.00% | 40.46% | 59.57% |
| pixel_loss | 30 | 1000 | 0.00% | 27.24% | 72.81% |
| pixel_loss | 40 | 1000 | 0.00% | 16.80% | 83.23% |
| resize_degradation | 25 | 1000 | 0.00% | 3.33% | 96.67% |
| resize_degradation | 35 | 1000 | 0.00% | 3.47% | 96.53% |
| resize_degradation | 50 | 1000 | 0.00% | 4.24% | 95.76% |
| resize_degradation | 75 | 1000 | 0.00% | 10.66% | 89.36% |
| resize_degradation | 100 | 1000 | 97.20% | 99.59% | 0.41% |
| threshold_error | -40 | 1000 | 0.20% | 28.70% | 71.64% |
| threshold_error | -30 | 1000 | 1.10% | 46.71% | 53.37% |
| threshold_error | -20 | 1000 | 1.80% | 53.07% | 47.03% |
| threshold_error | -10 | 1000 | 1.80% | 55.04% | 45.09% |
| threshold_error | 0 | 1000 | 1.40% | 56.44% | 43.61% |
| threshold_error | 10 | 1000 | 0.00% | 32.84% | 67.51% |
| threshold_error | 20 | 1000 | 0.00% | 12.89% | 87.46% |
| threshold_error | 30 | 1000 | 0.00% | 5.84% | 94.41% |
| threshold_error | 40 | 1000 | 0.00% | 3.97% | 96.23% |

## Most Common Character Confusions

| target_char | predicted_char | operation | count | degradation | intensity |
| --- | --- | --- | --- | --- | --- |
| V | W | substitution | 157 | resize_degradation | 75 |
| V | W | substitution | 155 | blur | 1 |
| V | W | substitution | 153 | resize_degradation | 50 |
| u | w | substitution | 151 | blur | 1 |
| S | B | substitution | 151 | dilation | 2 |
| S | B | substitution | 149 | dilation | 1 |
| V | B | substitution | 149 | dilation | 3 |
| V | W | substitution | 146 | blur | 3 |
| S | B | substitution | 145 | dilation | 3 |
| u | w | substitution | 145 | resize_degradation | 75 |
| V | W | substitution | 144 | blur | 1.5 |
| V | W | substitution | 144 | resize_degradation | 35 |
| V | W | substitution | 143 | blur | 2 |
| V | W | substitution | 143 | resize_degradation | 25 |
| V | B | substitution | 142 | dilation | 2 |

## Interpretation Notes

- Exact-match accuracy measures full CAPTCHA success and is the strictest metric.
- Character accuracy shows partial recognizer robustness when only some positions fail.
- Substitution-heavy failures suggest visual similarity problems; deletion-heavy failures suggest lost strokes or segmentation failure; insertion-heavy failures suggest background artifacts being read as text.
- The same prediction schema can be emitted by the later CNN pipeline for direct comparison by degradation and intensity.
