# CAPTCHA OCR/CNN Robustness Experiments

This project generates controlled text CAPTCHA datasets and evaluates OCR and
CNN recognizers under isolated image degradation. The goal is to compare where
off the shelf OCR, a clean-trained CNN, and an augmented CNN fail as CAPTCHA
information is progressively degraded.

Run all commands from the project root

## Project Layout

```text
captcha_generation/
  generate_captchas.py        Creates evaluation CAPTCHA datasets.

dataset/
  strings.csv                 Evaluation labels, shared by all degradations.
  clean/                      Clean evaluation CAPTCHA images.
  degraded/                   Isolated degradation datasets.

data/
  cnn_clean/                  Clean CNN train/validation data.

ocr/
  run_ocr.py                  Tesseract OCR evaluation pipeline.

cnn/
  common.py                   Shared CNN constants and label helpers.
  dataset.py                  CNN image loading.
  model.py                    Full-image CNN model.
  augmentations.py            Random degradation augmentation for training.
  generate_training_data.py   Separate CNN train/validation data generator.
  train_cnn.py                Clean CNN training.
  train_augmented_cnn.py      Augmented CNN training wrapper.
  predict_cnn.py              CNN evaluation on clean/degraded datasets.

evaluation/
  dataset.py                  Shared evaluation dataset discovery.
  metrics.py                  Shared OCR/CNN metrics and report generation.
  text.py                     OCR text normalization helpers.
  make_thesis_figures.py      Thesis graphs, confidence intervals, AUC scores.

results/
  ocr/                        OCR predictions, reports, CSV metrics.
  cnn/                        CNN checkpoints and evaluation reports.
  thesis_figures/             Final comparison graphs and thesis tables.
    degradation_charts/       Large per-degradation charts for thesis use.

requirements.txt              Python dependencies.
bak.pdf                       Thesis draft/context file.
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

The OCR step also needs the system `tesseract` binary. On macOS with Homebrew:

```bash
brew install tesseract
```

## 1. Generate Evaluation CAPTCHAs

Generate the 1,000 shared evaluation CAPTCHAs:

```bash
python3 captcha_generation/generate_captchas.py --out dataset --count 1000 --seed 12345
```

This creates:

```text
dataset/strings.csv
dataset/metadata.csv
dataset/clean/*.png
dataset/degraded/<degradation>/<intensity>/*.png
```

Each CAPTCHA is exactly 7 ASCII letters, uppercase/lowercase, no digits. The
lowercase `l` is excluded because it is visually ambiguous with uppercase `I`
in Arial. Image filenames are the CAPTCHA labels, for example `AUaZtxm.png`.

Main options:

```text
--out DIR              Output dataset directory. Default: dataset
--count N              Number of evaluation labels/images. Default: 1000
--seed N               Global deterministic seed. Default: 12345
--width N              Image width. Default: 280
--height N             Image height. Default: 80
--font-path PATH       Font file. Default: macOS Arial fallback path
--font-size N          Font size. Default: 36
--regenerate-labels    Replace existing strings.csv instead of reusing it
--degradations ...     Generate only selected degradation families
```

Available degradation families:

```text
pixel_loss
noise_background
noise_full
occlusion_white
occlusion_black
blur
resize_degradation
threshold_error
erosion
dilation
```

Examples:

```bash
python3 captcha_generation/generate_captchas.py --out dataset_pixel --count 1000 --degradations pixel_loss
python3 captcha_generation/generate_captchas.py --out /tmp/captcha_smoke --count 5 --seed 12345
```

## 2. Run OCR Evaluation

Run Tesseract OCR on the generated evaluation dataset:

```bash
python3 ocr/run_ocr.py --dataset dataset --out results/ocr/tesseract_lstm --workers 4 --force
```

Main outputs:

```text
results/ocr/tesseract_lstm/predictions.csv
results/ocr/tesseract_lstm/summary_by_condition.csv
results/ocr/tesseract_lstm/character_confusion.csv
results/ocr/tesseract_lstm/report.md
```

Main options:

```text
--dataset DIR          Evaluation dataset directory. Default: dataset
--out DIR              OCR result directory. Default: results/ocr/tesseract_lstm
--workers N            Parallel Tesseract workers
--limit N              Evaluate only first N images for smoke tests
--degradations ...     Evaluate only selected degradation names
--intensities ...      Evaluate only selected intensity folders
--force                Ignore old predictions.csv and rerun everything
--resume               Reuse completed predictions and run missing rows
--tesseract-bin PATH   Tesseract executable. Default: tesseract
--model-name NAME      Name recorded in reports. Default: tesseract_lstm
--psm N                Tesseract page segmentation mode. Default: 7
--timeout SECONDS      Per-image timeout. Default: 30
```

Smoke test:

```bash
python3 ocr/run_ocr.py --dataset dataset --out results/ocr/smoke --limit 10 --workers 2 --force
```

## 3. Generate CNN Training Data

Generate clean training and validation CAPTCHAs for CNN training. These labels
are separate from `dataset/strings.csv`, so evaluation labels are not memorized.

```bash
python3 cnn/generate_training_data.py --out data/cnn_clean --train-count 20000 --val-count 2000 --eval-strings dataset/strings.csv
```

Main outputs:

```text
data/cnn_clean/train/
data/cnn_clean/val/
data/cnn_clean/manifest.json
data/cnn_clean/character_distribution.csv
```

Main options:

```text
--out DIR              CNN training data directory. Default: data/cnn_clean
--train-count N        Number of training images. Default: 20000
--val-count N          Number of validation images. Default: 2000
--seed N               Training data seed. Default: 54321
--eval-strings PATH    Evaluation labels to exclude. Default: dataset/strings.csv
--width N              Image width. Default: 280
--height N             Image height. Default: 80
--font-path PATH       Font file
--font-size N          Font size. Default: 36
--force                Regenerate split labels and rerender images
```

## 4. Train Clean CNN

Train the CNN on clean CAPTCHA images only:

```bash
python3 cnn/train_cnn.py --data data/cnn_clean --out results/cnn/full_image_clean --epochs 25 --batch-size 64 --progress-every 25
```

Main outputs:

```text
results/cnn/full_image_clean/best.pt
results/cnn/full_image_clean/final.pt
results/cnn/full_image_clean/training_log.csv
results/cnn/full_image_clean/config.json
```

Main options:

```text
--data DIR             Train/validation data directory. Default: data/cnn_clean
--out DIR              Model output directory. Default: results/cnn/full_image_clean
--epochs N             Max training epochs. Default: 25
--batch-size N         Batch size. Default: 128
--lr FLOAT             Learning rate. Default: 0.001
--weight-decay FLOAT   Weight decay. Default: 0.0001
--workers N            DataLoader workers. Default: 0
--seed N               Training seed. Default: 12345
--patience N           Early stopping patience. Default: 6
--device DEVICE        auto, cpu, cuda, or mps. Default: auto
--augmentation POLICY  none or random_degradation. Default: none
--progress-every N     Print every N batches. Use 0 for epoch summaries only
```

## 5. Evaluate Clean CNN

Evaluate the clean-trained CNN on the same clean/degraded evaluation dataset:

```bash
python3 cnn/predict_cnn.py --dataset dataset --checkpoint results/cnn/full_image_clean/best.pt --out results/cnn/full_image_clean_eval --force
```

Main outputs:

```text
results/cnn/full_image_clean_eval/predictions.csv
results/cnn/full_image_clean_eval/summary_by_condition.csv
results/cnn/full_image_clean_eval/character_confusion.csv
results/cnn/full_image_clean_eval/report.md
```

Main options:

```text
--dataset DIR          Evaluation dataset directory. Default: dataset
--checkpoint PATH      CNN checkpoint. Default: results/cnn/full_image_clean/best.pt
--out DIR              Evaluation output directory
--batch-size N         Evaluation batch size. Default: 256
--workers N            DataLoader workers. Default: 0
--device DEVICE        auto, cpu, cuda, or mps. Default: auto
--limit N              Evaluate only first N images for smoke tests
--degradations ...     Evaluate only selected degradation names
--intensities ...      Evaluate only selected intensity folders
--force                Ignore old predictions.csv and rerun everything
--resume               Reuse completed predictions and run missing rows
```

## 6. Train Augmented CNN

Train the second CNN variant. It reuses the same clean training images, but
randomly applies degradations in memory during training:

```bash
python3 cnn/train_augmented_cnn.py --data data/cnn_clean --epochs 25 --batch-size 64 --progress-every 25
```

This is a wrapper around `cnn/train_cnn.py` with:

```text
--augmentation random_degradation
--out results/cnn/full_image_augmented
```

It accepts the same training options as `cnn/train_cnn.py`.

## 7. Evaluate Augmented CNN

Evaluate the augmented CNN on the same clean/degraded evaluation dataset:

```bash
python3 cnn/predict_cnn.py --dataset dataset --checkpoint results/cnn/full_image_augmented/best.pt --out results/cnn/full_image_augmented_eval --force
```

Use the same options described in the clean CNN evaluation section.

## 8. Generate Thesis Figures And Tables

After all three evaluations are complete, generate comparison graphs:

```bash
python3 evaluation/make_thesis_figures.py --out results/thesis_figures
```

Main outputs:

```text
results/thesis_figures/thesis_summary.md
results/thesis_figures/comparison_by_condition.csv
results/thesis_figures/condition_confidence_intervals.csv
results/thesis_figures/robustness_auc.csv
results/thesis_figures/grid_exact_match_accuracy_intensity_curves.png
results/thesis_figures/grid_character_accuracy_intensity_curves.png
results/thesis_figures/degradation_charts/*_exact_match_accuracy.png
results/thesis_figures/robustness_auc_exact_match_accuracy.png
results/thesis_figures/overall_accuracy_comparison.png
```

Main options:

```text
--ocr-dir DIR              OCR evaluation result directory
--cnn-clean-dir DIR        Clean CNN evaluation result directory
--cnn-augmented-dir DIR    Augmented CNN evaluation result directory
--out DIR                  Thesis figure output directory
--image-format FORMAT      png, svg, or pdf. Default: png
--dpi N                    Image DPI. Default: 180
--bootstrap-samples N      Bootstrap resamples for confidence intervals. Default: 500
--bootstrap-seed N         Bootstrap random seed
--ci-level FLOAT           Confidence interval level. Default: 0.95
```

For final exports, use more bootstrap samples and a higher DPI:

```bash
python3 evaluation/make_thesis_figures.py --out results/thesis_figures --dpi 220 --bootstrap-samples 1000
```

## Full Pipeline

These commands reproduce the main experiment in logical order:

```bash
python3 captcha_generation/generate_captchas.py --out dataset --count 1000 --seed 12345
python3 ocr/run_ocr.py --dataset dataset --out results/ocr/tesseract_lstm --workers 4 --force
python3 cnn/generate_training_data.py --out data/cnn_clean --train-count 20000 --val-count 2000 --eval-strings dataset/strings.csv
python3 cnn/train_cnn.py --data data/cnn_clean --out results/cnn/full_image_clean --epochs 25 --batch-size 64 --progress-every 25
python3 cnn/predict_cnn.py --dataset dataset --checkpoint results/cnn/full_image_clean/best.pt --out results/cnn/full_image_clean_eval --force
python3 cnn/train_augmented_cnn.py --data data/cnn_clean --epochs 25 --batch-size 64 --progress-every 25
python3 cnn/predict_cnn.py --dataset dataset --checkpoint results/cnn/full_image_augmented/best.pt --out results/cnn/full_image_augmented_eval --force
python3 evaluation/make_thesis_figures.py --out results/thesis_figures
```
