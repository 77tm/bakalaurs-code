# Recognition Evaluation Report

## Run

- **method**: `ocr`
- **model**: `tesseract_lstm`
- **tesseract_version**: `tesseract 5.5.2`
- **dataset**: `dataset`
- **samples**: `62000`
- **workers**: `4`
- **config**: `-l eng --oem 1 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz -c load_system_dawg=0 -c load_freq_dawg=0`

## Overall Metrics

- Images evaluated: 62000
- Exact CAPTCHA accuracy: 47.86%
- Character accuracy: 72.22%
- Character error rate: 31.00%
- Mean edit distance: 2.169952
- Blank output rate: 18.38%

## Best Conditions

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| resize_degradation | 50 | 1000 | 88.50% | 98.66% | 1.86% |
| blur | 0.5 | 1000 | 88.40% | 98.64% | 1.90% |
| resize_degradation | 75 | 1000 | 88.30% | 98.66% | 1.94% |
| blur | 1 | 1000 | 88.10% | 98.71% | 1.97% |
| blur | 1.5 | 1000 | 87.80% | 98.49% | 2.10% |

## Worst Conditions

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| occlusion_black | 30 | 1000 | 0.00% | 13.79% | 113.70% |
| noise_background | 10 | 1000 | 0.00% | 0.00% | 100.00% |
| noise_full | 20 | 1000 | 0.00% | 0.09% | 99.91% |
| threshold_error | 40 | 1000 | 0.00% | 0.34% | 99.79% |
| noise_background | 15 | 1000 | 0.00% | 0.70% | 99.30% |

## Condition Summary

| degradation | intensity | n | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- | --- |
| clean | 0 | 1000 | 87.60% | 98.57% | 2.11% |
| blur | 0 | 1000 | 87.60% | 98.57% | 2.11% |
| blur | 0.5 | 1000 | 88.40% | 98.64% | 1.90% |
| blur | 1 | 1000 | 88.10% | 98.71% | 1.97% |
| blur | 1.5 | 1000 | 87.80% | 98.49% | 2.10% |
| blur | 2 | 1000 | 83.80% | 97.86% | 2.80% |
| blur | 3 | 1000 | 45.30% | 87.74% | 14.17% |
| dilation | 0 | 1000 | 87.60% | 98.57% | 2.11% |
| dilation | 1 | 1000 | 87.00% | 98.49% | 2.14% |
| dilation | 2 | 1000 | 64.90% | 89.83% | 10.77% |
| dilation | 3 | 1000 | 33.40% | 60.31% | 40.36% |
| erosion | 0 | 1000 | 87.60% | 98.57% | 2.11% |
| erosion | 1 | 1000 | 40.10% | 90.03% | 13.37% |
| erosion | 2 | 1000 | 12.60% | 63.17% | 40.83% |
| erosion | 3 | 1000 | 5.00% | 61.59% | 46.01% |
| noise_background | 0 | 1000 | 87.60% | 98.57% | 2.11% |
| noise_background | 1 | 1000 | 67.50% | 93.86% | 7.27% |
| noise_background | 2 | 1000 | 34.10% | 61.50% | 40.59% |
| noise_background | 5 | 1000 | 3.80% | 10.54% | 90.20% |
| noise_background | 10 | 1000 | 0.00% | 0.00% | 100.00% |
| noise_background | 15 | 1000 | 0.00% | 0.70% | 99.30% |
| noise_background | 20 | 1000 | 0.60% | 6.64% | 93.44% |
| noise_full | 0 | 1000 | 87.60% | 98.57% | 2.11% |
| noise_full | 1 | 1000 | 76.10% | 96.67% | 4.34% |
| noise_full | 2 | 1000 | 65.60% | 93.56% | 7.66% |
| noise_full | 5 | 1000 | 19.00% | 42.09% | 60.21% |
| noise_full | 10 | 1000 | 2.30% | 9.96% | 90.79% |
| noise_full | 15 | 1000 | 0.70% | 1.94% | 98.07% |
| noise_full | 20 | 1000 | 0.00% | 0.09% | 99.91% |
| occlusion_black | 0 | 1000 | 87.60% | 98.57% | 2.11% |
| occlusion_black | 5 | 1000 | 12.10% | 83.04% | 28.27% |
| occlusion_black | 10 | 1000 | 0.60% | 61.84% | 63.10% |
| occlusion_black | 15 | 1000 | 0.10% | 47.40% | 73.89% |
| occlusion_black | 20 | 1000 | 0.00% | 34.47% | 94.24% |
| occlusion_black | 30 | 1000 | 0.00% | 13.79% | 113.70% |
| occlusion_white | 0 | 1000 | 87.60% | 98.57% | 2.11% |
| occlusion_white | 5 | 1000 | 80.20% | 97.77% | 3.37% |
| occlusion_white | 10 | 1000 | 70.00% | 96.34% | 5.53% |
| occlusion_white | 15 | 1000 | 44.60% | 90.76% | 12.50% |
| occlusion_white | 20 | 1000 | 29.10% | 86.43% | 19.27% |
| occlusion_white | 30 | 1000 | 9.70% | 70.86% | 37.91% |
| pixel_loss | 0 | 1000 | 87.60% | 98.57% | 2.11% |
| pixel_loss | 5 | 1000 | 77.80% | 97.30% | 3.87% |
| pixel_loss | 10 | 1000 | 66.20% | 95.47% | 6.31% |
| pixel_loss | 15 | 1000 | 55.10% | 93.36% | 9.01% |
| pixel_loss | 20 | 1000 | 44.00% | 91.24% | 11.90% |
| pixel_loss | 30 | 1000 | 24.80% | 83.14% | 21.09% |
| pixel_loss | 40 | 1000 | 7.70% | 48.74% | 54.39% |
| resize_degradation | 25 | 1000 | 60.40% | 93.23% | 8.21% |
| resize_degradation | 35 | 1000 | 84.90% | 98.10% | 2.61% |
| resize_degradation | 50 | 1000 | 88.50% | 98.66% | 1.86% |
| resize_degradation | 75 | 1000 | 88.30% | 98.66% | 1.94% |
| resize_degradation | 100 | 1000 | 87.60% | 98.57% | 2.11% |
| threshold_error | -40 | 1000 | 6.10% | 58.14% | 42.49% |
| threshold_error | -30 | 1000 | 49.00% | 89.59% | 11.56% |
| threshold_error | -20 | 1000 | 75.20% | 97.13% | 4.36% |
| threshold_error | -10 | 1000 | 73.80% | 97.03% | 4.50% |
| threshold_error | 0 | 1000 | 77.20% | 97.33% | 3.86% |
| threshold_error | 10 | 1000 | 55.20% | 88.84% | 12.49% |
| threshold_error | 20 | 1000 | 4.50% | 18.77% | 82.30% |
| threshold_error | 30 | 1000 | 0.20% | 1.94% | 98.29% |
| threshold_error | 40 | 1000 | 0.00% | 0.34% | 99.79% |

## Most Common Character Confusions

| target_char | predicted_char | operation | count | degradation | intensity |
| --- | --- | --- | --- | --- | --- |
| <INS> | i | insertion | 687 | occlusion_black | 10 |
| <INS> | I | insertion | 638 | occlusion_black | 20 |
| <INS> | I | insertion | 459 | occlusion_black | 10 |
| <INS> | I | insertion | 431 | occlusion_black | 30 |
| <INS> | I | insertion | 430 | occlusion_black | 15 |
| <INS> | i | insertion | 401 | occlusion_black | 15 |
| <INS> | i | insertion | 380 | occlusion_black | 5 |
| <INS> | i | insertion | 308 | occlusion_black | 20 |
| <INS> | A | insertion | 259 | occlusion_black | 30 |
| <INS> | I | insertion | 175 | occlusion_black | 5 |
| W | <DEL> | deletion | 161 | noise_background | 10 |
| W | <DEL> | deletion | 161 | noise_full | 15 |
| M | <DEL> | deletion | 160 | noise_background | 10 |
| M | <DEL> | deletion | 160 | noise_full | 20 |
| W | <DEL> | deletion | 159 | noise_background | 15 |

## Interpretation Notes

- Exact-match accuracy measures full CAPTCHA success and is the strictest metric.
- Character accuracy shows partial recognizer robustness when only some positions fail.
- Substitution-heavy failures suggest visual similarity problems; deletion-heavy failures suggest lost strokes or segmentation failure; insertion-heavy failures suggest background artifacts being read as text.
- The same prediction schema can be emitted by the later CNN pipeline for direct comparison by degradation and intensity.
