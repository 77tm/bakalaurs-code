# Recognition Evaluation Report

## Run

- **method**: `cnn`
- **model**: `full_image_clean`
- **checkpoint**: `results/cnn/full_image_clean/best.pt`
- **checkpoint_epoch**: `19`
- **dataset**: `dataset`
- **samples**: `62000`
- **device**: `mps`
- **architecture**: `full-image CNN with seven 51-class output heads`

## Overall Metrics

- Images evaluated: 62000
- Exact CAPTCHA accuracy: 18.56%
- Character accuracy: 35.09%
- Character error rate: 64.98%
- Mean edit distance: 4.548500
- Blank output rate: 0.00%

## Best Conditions

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| clean | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| blur | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| dilation | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| erosion | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| noise_background | 0 | 1000 | 97.70% | 99.66% | 0.36% |

## Worst Conditions

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| noise_background | 15 | 1000 | 0.00% | 1.83% | 98.23% |
| noise_background | 20 | 1000 | 0.00% | 1.90% | 98.16% |
| noise_full | 10 | 1000 | 0.00% | 1.93% | 98.16% |
| noise_background | 10 | 1000 | 0.00% | 1.93% | 98.14% |
| noise_full | 20 | 1000 | 0.00% | 1.94% | 98.11% |

## Condition Summary

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| clean | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| blur | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| blur | 0.5 | 1000 | 14.30% | 75.16% | 24.91% |
| blur | 1 | 1000 | 0.00% | 5.04% | 95.00% |
| blur | 1.5 | 1000 | 0.00% | 3.11% | 96.90% |
| blur | 2 | 1000 | 0.00% | 2.89% | 97.11% |
| blur | 3 | 1000 | 0.00% | 2.81% | 97.19% |
| dilation | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| dilation | 1 | 1000 | 0.80% | 51.00% | 49.04% |
| dilation | 2 | 1000 | 0.00% | 16.74% | 83.29% |
| dilation | 3 | 1000 | 0.00% | 6.34% | 93.67% |
| erosion | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| erosion | 1 | 1000 | 0.00% | 10.94% | 89.10% |
| erosion | 2 | 1000 | 0.00% | 3.63% | 96.39% |
| erosion | 3 | 1000 | 0.00% | 4.23% | 95.77% |
| noise_background | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| noise_background | 1 | 1000 | 0.00% | 2.74% | 97.34% |
| noise_background | 2 | 1000 | 0.00% | 2.06% | 98.01% |
| noise_background | 5 | 1000 | 0.00% | 2.01% | 98.09% |
| noise_background | 10 | 1000 | 0.00% | 1.93% | 98.14% |
| noise_background | 15 | 1000 | 0.00% | 1.83% | 98.23% |
| noise_background | 20 | 1000 | 0.00% | 1.90% | 98.16% |
| noise_full | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| noise_full | 1 | 1000 | 0.00% | 6.79% | 93.37% |
| noise_full | 2 | 1000 | 0.00% | 2.71% | 97.37% |
| noise_full | 5 | 1000 | 0.00% | 2.04% | 98.00% |
| noise_full | 10 | 1000 | 0.00% | 1.93% | 98.16% |
| noise_full | 15 | 1000 | 0.00% | 2.00% | 98.07% |
| noise_full | 20 | 1000 | 0.00% | 1.94% | 98.11% |
| occlusion_black | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| occlusion_black | 5 | 1000 | 0.10% | 32.66% | 67.59% |
| occlusion_black | 10 | 1000 | 0.00% | 7.53% | 92.53% |
| occlusion_black | 15 | 1000 | 0.10% | 41.99% | 58.04% |
| occlusion_black | 20 | 1000 | 0.10% | 30.51% | 69.50% |
| occlusion_black | 30 | 1000 | 0.00% | 19.41% | 80.60% |
| occlusion_white | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| occlusion_white | 5 | 1000 | 51.70% | 90.19% | 9.93% |
| occlusion_white | 10 | 1000 | 9.60% | 68.19% | 32.06% |
| occlusion_white | 15 | 1000 | 8.80% | 68.97% | 31.24% |
| occlusion_white | 20 | 1000 | 2.40% | 50.44% | 49.76% |
| occlusion_white | 30 | 1000 | 0.00% | 15.54% | 84.50% |
| pixel_loss | 0 | 1000 | 97.70% | 99.66% | 0.36% |
| pixel_loss | 5 | 1000 | 70.40% | 95.00% | 5.00% |
| pixel_loss | 10 | 1000 | 8.40% | 69.93% | 30.11% |
| pixel_loss | 15 | 1000 | 0.30% | 46.39% | 53.67% |
| pixel_loss | 20 | 1000 | 0.50% | 29.90% | 70.19% |
| pixel_loss | 30 | 1000 | 0.00% | 12.73% | 87.31% |
| pixel_loss | 40 | 1000 | 0.00% | 5.70% | 94.31% |
| resize_degradation | 25 | 1000 | 0.00% | 2.87% | 97.13% |
| resize_degradation | 35 | 1000 | 0.00% | 3.00% | 97.00% |
| resize_degradation | 50 | 1000 | 0.00% | 3.74% | 96.26% |
| resize_degradation | 75 | 1000 | 0.00% | 9.61% | 90.41% |
| resize_degradation | 100 | 1000 | 97.70% | 99.66% | 0.36% |
| threshold_error | -40 | 1000 | 0.00% | 26.49% | 73.79% |
| threshold_error | -30 | 1000 | 0.60% | 42.46% | 57.64% |
| threshold_error | -20 | 1000 | 1.00% | 49.14% | 51.00% |
| threshold_error | -10 | 1000 | 1.90% | 53.16% | 46.94% |
| threshold_error | 0 | 1000 | 2.70% | 56.96% | 43.16% |
| threshold_error | 10 | 1000 | 0.00% | 22.43% | 77.81% |
| threshold_error | 20 | 1000 | 0.00% | 6.61% | 93.59% |
| threshold_error | 30 | 1000 | 0.00% | 2.70% | 97.36% |
| threshold_error | 40 | 1000 | 0.00% | 2.84% | 97.24% |

## Most Common Character Confusions

| target_char | predicted_char | operation | count | degradation | intensity |
| --- | --- | --- | --- | --- | --- |
| M | W | substitution | 160 | blur | 3 |
| M | W | substitution | 157 | resize_degradation | 25 |
| T | W | substitution | 156 | blur | 3 |
| M | W | substitution | 155 | blur | 2 |
| M | i | substitution | 155 | erosion | 2 |
| M | W | substitution | 154 | resize_degradation | 35 |
| W | i | substitution | 153 | erosion | 2 |
| M | i | substitution | 153 | erosion | 3 |
| T | W | substitution | 153 | resize_degradation | 25 |
| M | W | substitution | 151 | blur | 1.5 |
| T | W | substitution | 151 | blur | 2 |
| T | W | substitution | 150 | resize_degradation | 35 |
| U | W | substitution | 149 | blur | 3 |
| M | W | substitution | 149 | resize_degradation | 50 |
| U | W | substitution | 147 | resize_degradation | 25 |

## Interpretation Notes

- Exact-match accuracy measures full CAPTCHA success and is the strictest metric.
- Character accuracy shows partial recognizer robustness when only some positions fail.
- Substitution-heavy failures suggest visual similarity problems; deletion-heavy failures suggest lost strokes or segmentation failure; insertion-heavy failures suggest background artifacts being read as text.
- The same prediction schema can be emitted by the later CNN pipeline for direct comparison by degradation and intensity.
