# Thesis Figures Summary

## How To Use These Results

Use exact-match accuracy as the main CAPTCHA-solving metric because one wrong character makes the full CAPTCHA wrong. Use character accuracy and CER as supporting metrics because they show partial recognition damage and make failure curves smoother.

The strongest thesis figures are the intensity curves: they show how each recognizer degrades as only one information-loss factor changes. Error bars show 95% bootstrap confidence intervals computed over CAPTCHA images with 500 resamples. Robustness AUC compresses each intensity curve into one score, where 100% means the recognizer stayed perfect across the tested range.

## Recommended Figures

- `overall_accuracy_comparison.png`: one-slide overview of OCR vs both CNN variants.
- `clean_baseline_accuracy.png`: proves the methods can solve the controlled clean task before degradation.
- `grid_exact_match_accuracy_intensity_curves.png`: main robustness figure for full CAPTCHA correctness, with bootstrap confidence intervals.
- `grid_character_accuracy_intensity_curves.png`: supporting figure for partial character survival.
- `robustness_auc_exact_match_accuracy.png`: compact robustness score by method and degradation.
- `exact_accuracy_drop_by_degradation.png`: compact view of within-family degradation impact.
- `clean_to_worst_exact_accuracy_drop_by_degradation.png`: compact view of damage relative to the normal clean CAPTCHA baseline.
- `failure_modes_overall.png` and `top_confusions.md`: evidence for what kind of recognition errors dominate.

## Overall Results

| method | n | exact_match_accuracy | character_accuracy | cer | mean_edit_distance |
| --- | --- | --- | --- | --- | --- |
| OCR Tesseract LSTM | 62000 | 41.65% | 70.98% | 32.41% | 2.2690 |
| CNN clean-trained | 62000 | 18.04% | 36.42% | 63.65% | 4.4555 |
| CNN augmented-trained | 62000 | 72.76% | 84.89% | 15.15% | 1.0603 |

## Clean Baseline

| method | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- |
| OCR Tesseract LSTM | 77.90% | 97.19% | 3.64% |
| CNN clean-trained | 97.20% | 99.59% | 0.41% |
| CNN augmented-trained | 98.00% | 99.70% | 0.30% |

## Weakest Mean Degradation Per Method

| method | degradation | exact_match_accuracy | character_accuracy | cer |
| --- | --- | --- | --- | --- |
| OCR Tesseract LSTM | Black occlusion | 2.18% | 47.41% | 75.71% |
| CNN clean-trained | Resize | 0.00% | 5.42% | 94.58% |
| CNN augmented-trained | Dilation | 33.13% | 55.73% | 44.30% |

## Largest Family-Baseline-To-Worst Drops

| method | degradation | baseline_intensity | worst_intensity | exact_drop_pp | character_drop_pp |
| --- | --- | --- | --- | --- | --- |
| OCR Tesseract LSTM | Background noise | 0 | 10 | 77.90 | 96.93 |
| CNN clean-trained | Blur | 0 | 3 | 97.20 | 96.50 |
| CNN augmented-trained | Blur | 0 | 3 | 98.00 | 97.41 |

## Largest Clean-Baseline-To-Worst Drops

| method | degradation | worst_intensity | clean_to_worst_exact_drop_pp | clean_to_worst_character_drop_pp |
| --- | --- | --- | --- | --- |
| OCR Tesseract LSTM | Threshold error | 40 | 77.90 | 96.90 |
| CNN clean-trained | Blur | 3 | 97.20 | 96.50 |
| CNN augmented-trained | Blur | 3 | 98.00 | 97.41 |

## Best Exact-Match Robustness AUC By Degradation

| degradation | method | robustness_auc_percent | baseline_value | worst_value | worst_intensity |
| --- | --- | --- | --- | --- | --- |
| Blur | OCR Tesseract LSTM | 69.43% | 77.90% | 36.90% | 3 |
| Resize | CNN augmented-trained | 85.10% | 98.00% | 0.00% | 25 |
| Pixel loss | CNN augmented-trained | 93.74% | 98.00% | 75.10% | 40 |
| Threshold error | CNN augmented-trained | 52.56% | 92.20% | 0.00% | 30 |
| Background noise | CNN augmented-trained | 62.54% | 98.00% | 0.00% | 20 |
| Full-image noise | CNN augmented-trained | 95.73% | 98.00% | 86.10% | 20 |
| White occlusion | CNN augmented-trained | 96.23% | 98.00% | 94.50% | 30 |
| Black occlusion | CNN augmented-trained | 41.43% | 98.00% | 0.10% | 30 |
| Erosion | CNN augmented-trained | 84.67% | 98.00% | 65.90% | 2 |
| Dilation | OCR Tesseract LSTM | 60.80% | 77.90% | 27.10% | 3 |

## Augmented CNN Mean Exact-Accuracy Advantage

Positive values mean the augmented CNN is better for that degradation family.

### Against Clean-Trained CNN

| degradation | left_method | right_method | delta_pp |
| --- | --- | --- | --- |
| Full-image noise | CNN augmented-trained | CNN clean-trained | +95.47 |
| Erosion | CNN augmented-trained | CNN clean-trained | +84.43 |
| Pixel loss | CNN augmented-trained | CNN clean-trained | +82.38 |
| White occlusion | CNN augmented-trained | CNN clean-trained | +82.02 |
| Background noise | CNN augmented-trained | CNN clean-trained | +66.17 |
| Resize | CNN augmented-trained | CNN clean-trained | +64.27 |
| Blur | CNN augmented-trained | CNN clean-trained | +57.00 |
| Threshold error | CNN augmented-trained | CNN clean-trained | +40.89 |
| Black occlusion | CNN augmented-trained | CNN clean-trained | +39.54 |
| Dilation | CNN augmented-trained | CNN clean-trained | +33.13 |

### Against OCR

| degradation | left_method | right_method | delta_pp |
| --- | --- | --- | --- |
| Full-image noise | CNN augmented-trained | OCR Tesseract LSTM | +71.73 |
| Erosion | CNN augmented-trained | OCR Tesseract LSTM | +68.27 |
| Pixel loss | CNN augmented-trained | OCR Tesseract LSTM | +55.08 |
| White occlusion | CNN augmented-trained | OCR Tesseract LSTM | +54.76 |
| Background noise | CNN augmented-trained | OCR Tesseract LSTM | +51.32 |
| Black occlusion | CNN augmented-trained | OCR Tesseract LSTM | +37.66 |
| Dilation | CNN augmented-trained | OCR Tesseract LSTM | -19.20 |
| Threshold error | CNN augmented-trained | OCR Tesseract LSTM | +12.49 |
| Blur | CNN augmented-trained | OCR Tesseract LSTM | -10.68 |
| Resize | CNN augmented-trained | OCR Tesseract LSTM | -5.93 |

## Top Confusion Rows

| method | degradation | intensity | target_char | predicted_char | operation | count |
| --- | --- | --- | --- | --- | --- | --- |
| OCR Tesseract LSTM | Black occlusion | 20 | <INS> | I | insertion | 569 |
| OCR Tesseract LSTM | Black occlusion | 10 | <INS> | i | insertion | 516 |
| OCR Tesseract LSTM | Black occlusion | 15 | <INS> | I | insertion | 447 |
| OCR Tesseract LSTM | Black occlusion | 10 | <INS> | I | insertion | 434 |
| OCR Tesseract LSTM | Black occlusion | 30 | <INS> | I | insertion | 393 |
| OCR Tesseract LSTM | Black occlusion | 5 | <INS> | i | insertion | 333 |
| OCR Tesseract LSTM | Black occlusion | 15 | <INS> | i | insertion | 314 |
| OCR Tesseract LSTM | Black occlusion | 30 | <INS> | A | insertion | 281 |
| OCR Tesseract LSTM | Black occlusion | 20 | <INS> | i | insertion | 239 |
| OCR Tesseract LSTM | Black occlusion | 10 | <INS> | l | insertion | 197 |
| OCR Tesseract LSTM | Black occlusion | 20 | <INS> | l | insertion | 187 |
| OCR Tesseract LSTM | Black occlusion | 15 | <INS> | l | insertion | 160 |
| OCR Tesseract LSTM | Background noise | 10 | V | <DEL> | deletion | 158 |
| OCR Tesseract LSTM | Full-image noise | 20 | V | <DEL> | deletion | 157 |
| OCR Tesseract LSTM | Threshold error | 30 | V | <DEL> | deletion | 157 |

## Writing Notes

- Report clean baseline first, then discuss robustness under isolated degradation families.
- For each family, describe the curve shape: gradual decline, sudden collapse, or non-monotonic behavior.
- Use robustness AUC when you need one compact number for a method under one degradation family.
- Treat exact-match accuracy as the strict endpoint and character accuracy/CER as diagnostic evidence.
- Use deletion-heavy failures as evidence of lost character information; insertion-heavy failures as evidence that clutter/background features are being interpreted as characters.
- Keep augmented CNN separate from clean-trained CNN: it answers a different question, namely whether training exposure to synthetic degradation improves robustness.
