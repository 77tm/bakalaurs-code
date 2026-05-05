# OCR Evaluation Report

## Run

- **method**: `ocr`
- **model**: `tesseract_lstm`
- **tesseract_version**: `tesseract 5.5.2`
- **dataset**: `dataset`
- **samples**: `62000`
- **workers**: `4`
- **config**: `-l eng --oem 1 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz -c load_system_dawg=0 -c load_freq_dawg=0`

## Overall Metrics

- Images evaluated: 62000
- Exact CAPTCHA accuracy: 41.65%
- Character accuracy: 70.98%
- Character error rate: 32.41%
- Mean edit distance: 2.268952
- Blank output rate: 18.31%

## Best Conditions

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| resize_degradation | 50 | 1000 | 79.10% | 97.24% | 3.39% |
| resize_degradation | 75 | 1000 | 78.30% | 97.23% | 3.61% |
| blur | 1 | 1000 | 78.10% | 97.10% | 3.66% |
| clean | 0 | 1000 | 77.90% | 97.19% | 3.64% |
| blur | 0 | 1000 | 77.90% | 97.19% | 3.64% |

## Worst Conditions

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| occlusion_black | 30 | 1000 | 0.00% | 13.26% | 112.73% |
| threshold_error | 40 | 1000 | 0.00% | 0.29% | 99.79% |
| noise_background | 10 | 1000 | 0.00% | 0.26% | 99.74% |
| occlusion_black | 20 | 1000 | 0.00% | 34.11% | 95.10% |
| occlusion_black | 15 | 1000 | 0.00% | 47.44% | 75.17% |

## Condition Summary

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| clean | 0 | 1000 | 77.90% | 97.19% | 3.64% |
| blur | 0 | 1000 | 77.90% | 97.19% | 3.64% |
| blur | 0.5 | 1000 | 77.70% | 97.17% | 3.67% |
| blur | 1 | 1000 | 78.10% | 97.10% | 3.66% |
| blur | 1.5 | 1000 | 76.50% | 96.96% | 3.79% |
| blur | 2 | 1000 | 72.30% | 96.17% | 4.77% |
| blur | 3 | 1000 | 36.90% | 85.09% | 17.33% |
| dilation | 0 | 1000 | 77.90% | 97.19% | 3.64% |
| dilation | 1 | 1000 | 74.60% | 96.43% | 4.29% |
| dilation | 2 | 1000 | 55.30% | 88.21% | 12.83% |
| dilation | 3 | 1000 | 27.10% | 59.09% | 41.81% |
| erosion | 0 | 1000 | 77.90% | 97.19% | 3.64% |
| erosion | 1 | 1000 | 32.30% | 88.04% | 15.11% |
| erosion | 2 | 1000 | 11.00% | 61.36% | 42.94% |
| erosion | 3 | 1000 | 5.20% | 61.21% | 46.29% |
| noise_background | 0 | 1000 | 77.90% | 97.19% | 3.64% |
| noise_background | 1 | 1000 | 56.40% | 91.90% | 9.57% |
| noise_background | 2 | 1000 | 28.90% | 61.50% | 41.06% |
| noise_background | 5 | 1000 | 3.30% | 9.60% | 91.31% |
| noise_background | 10 | 1000 | 0.00% | 0.26% | 99.74% |
| noise_background | 15 | 1000 | 0.10% | 1.16% | 98.87% |
| noise_background | 20 | 1000 | 0.40% | 5.24% | 94.83% |
| noise_full | 0 | 1000 | 77.90% | 97.19% | 3.64% |
| noise_full | 1 | 1000 | 66.30% | 95.01% | 6.20% |
| noise_full | 2 | 1000 | 55.70% | 91.59% | 9.84% |
| noise_full | 5 | 1000 | 16.50% | 41.57% | 61.20% |
| noise_full | 10 | 1000 | 3.40% | 12.13% | 88.87% |
| noise_full | 15 | 1000 | 0.40% | 1.40% | 98.63% |
| noise_full | 20 | 1000 | 0.10% | 0.10% | 99.90% |
| occlusion_black | 0 | 1000 | 77.90% | 97.19% | 3.64% |
| occlusion_black | 5 | 1000 | 10.20% | 81.91% | 30.29% |
| occlusion_black | 10 | 1000 | 0.70% | 60.31% | 65.24% |
| occlusion_black | 15 | 1000 | 0.00% | 47.44% | 75.17% |
| occlusion_black | 20 | 1000 | 0.00% | 34.11% | 95.10% |
| occlusion_black | 30 | 1000 | 0.00% | 13.26% | 112.73% |
| occlusion_white | 0 | 1000 | 77.90% | 97.19% | 3.64% |
| occlusion_white | 5 | 1000 | 71.40% | 96.20% | 4.94% |
| occlusion_white | 10 | 1000 | 62.60% | 94.80% | 7.00% |
| occlusion_white | 15 | 1000 | 38.70% | 89.50% | 14.49% |
| occlusion_white | 20 | 1000 | 25.40% | 84.79% | 20.80% |
| occlusion_white | 30 | 1000 | 9.00% | 68.64% | 40.06% |
| pixel_loss | 0 | 1000 | 77.90% | 97.19% | 3.64% |
| pixel_loss | 5 | 1000 | 66.90% | 95.71% | 5.76% |
| pixel_loss | 10 | 1000 | 56.40% | 93.84% | 8.17% |
| pixel_loss | 15 | 1000 | 45.80% | 91.60% | 11.16% |
| pixel_loss | 20 | 1000 | 34.50% | 88.31% | 14.56% |
| pixel_loss | 30 | 1000 | 18.80% | 80.96% | 23.47% |
| pixel_loss | 40 | 1000 | 6.10% | 46.07% | 56.71% |
| resize_degradation | 25 | 1000 | 48.70% | 91.21% | 10.93% |
| resize_degradation | 35 | 1000 | 74.70% | 96.47% | 4.36% |
| resize_degradation | 50 | 1000 | 79.10% | 97.24% | 3.39% |
| resize_degradation | 75 | 1000 | 78.30% | 97.23% | 3.61% |
| resize_degradation | 100 | 1000 | 77.90% | 97.19% | 3.64% |
| threshold_error | -40 | 1000 | 6.50% | 56.90% | 43.81% |
| threshold_error | -30 | 1000 | 42.30% | 87.49% | 13.79% |
| threshold_error | -20 | 1000 | 65.80% | 95.74% | 5.79% |
| threshold_error | -10 | 1000 | 64.00% | 95.29% | 6.33% |
| threshold_error | 0 | 1000 | 65.50% | 95.51% | 5.94% |
| threshold_error | 10 | 1000 | 49.30% | 88.03% | 13.40% |
| threshold_error | 20 | 1000 | 4.10% | 20.41% | 80.77% |
| threshold_error | 30 | 1000 | 0.10% | 1.07% | 99.16% |
| threshold_error | 40 | 1000 | 0.00% | 0.29% | 99.79% |

## Most Common Character Confusions

| target_char | predicted_char | operation | count | degradation | intensity |
| --- | --- | --- | --- | --- | --- |
| <INS> | I | insertion | 569 | occlusion_black | 20 |
| <INS> | i | insertion | 516 | occlusion_black | 10 |
| <INS> | I | insertion | 447 | occlusion_black | 15 |
| <INS> | I | insertion | 434 | occlusion_black | 10 |
| <INS> | I | insertion | 393 | occlusion_black | 30 |
| <INS> | i | insertion | 333 | occlusion_black | 5 |
| <INS> | i | insertion | 314 | occlusion_black | 15 |
| <INS> | A | insertion | 281 | occlusion_black | 30 |
| <INS> | i | insertion | 239 | occlusion_black | 20 |
| <INS> | l | insertion | 197 | occlusion_black | 10 |
| <INS> | l | insertion | 187 | occlusion_black | 20 |
| <INS> | l | insertion | 160 | occlusion_black | 15 |
| V | <DEL> | deletion | 158 | noise_background | 10 |
| V | <DEL> | deletion | 157 | noise_full | 20 |
| <INS> | I | insertion | 157 | occlusion_black | 5 |

## Interpretation Notes

- Exact-match accuracy measures full CAPTCHA success and is the strictest metric.
- Character accuracy shows partial recognizer robustness when only some positions fail.
- Substitution-heavy failures suggest visual similarity problems; deletion-heavy failures suggest lost strokes or segmentation failure; insertion-heavy failures suggest background artifacts being read as text.
- The same prediction schema can be emitted by the later CNN pipeline for direct comparison by degradation and intensity.
