# Facial Emotion Recognition for NICO

This repository contains the PyTorch facial emotion recognition pipeline used for the thesis experiments and a simple inference interface for testing the trained model on images, folders, a laptop camera, or the NICO camera.

## Emotion labels

The model predicts seven classes:

| Index | Emotion |
|---:|---|
| 0 | neutral |
| 1 | happiness |
| 2 | sadness |
| 3 | surprise |
| 4 | fear |
| 5 | disgust |
| 6 | anger |

## Installation

Python 3.10

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install a CUDA-compatible PyTorch build if the default installation does not match your system.

## Dataset format

Training and test folders must contain one subfolder per class:

```text
data/separated_dataset/0
data/separated_dataset/1
...
data/separated_dataset/6

data/separated_test_dataset/0
data/separated_test_dataset/1
...
data/separated_test_dataset/6
```

Each class folder should contain image files such as `.jpg`, `.jpeg`, `.png`, `.bmp`, or `.webp`.

## Training one model

Example reference run:

```bash
python pipeline/main.py \
  --train_root data/separated_dataset \
  --test_root data/separated_test_dataset \
  --output_dir outputs \
  --experiment_name final_reference_s42 \
  --seed 42 \
  --epochs 60 \
  --batch_size 128 \
  --learning_rate 1e-5 \
  --dropout 0.3 \
  --use_class_weights true \
  --use_oversampling true \
  --oversampling_mode sqrt \
  --oversampling_cap 6 \
  --use_virtual_epochs true \
  --virtual_epoch_fraction 0.1
```

## Running predefined experiment groups

```bash
bash run_experiments.sh core
bash run_experiments.sh lr
bash run_experiments.sh dropout
bash run_experiments.sh erasing
```

## Simple model testing

### Predict one image

```bash
python pipeline/infer.py image \
  --checkpoint checkpoints/best_loss_model.pth \
  --input pipeline/examples/neutral_0.jpg
```

### Predict all images in a folder

```bash
python pipeline/infer.py folder \
  --checkpoint checkpoints/best_loss_model.pth \
  --input examples \
  --out predictions.csv
```

### Run live on a laptop camera

```bash
python pipeline/infer.py camera \
  --checkpoint checkpoints/best_loss_model.pth \
  --camera 0 \
  --show
```

Press `q` or `Esc` to exit the camera window.

### Run live on the NICO/laptop camera and send NICO expressions

Use this when the Arduino/NICO face controller is connected. You may need to change the value of --camera to suit your setup.

```bash
python pipeline/infer.py camera \
  --checkpoint checkpoints/best_loss_model.pth \
  --camera 0 \
  --show \
  --port /dev/ttyACM0
```

The script sends a serial command only when the predicted emotion changes and the confidence is at least `--min-confidence`.

## Trial-based NICO experiment mode

For a structured participant/demo trial, use `nico_fer_live.py` instead of `infer.py`:

```bash
python pipeline/nico_fer_live.py \
  --checkpoint checkpoints/best_loss_model.pth \
  --participant P001 \
  --camera 0 \
  --show \
  --dry-run \
  --out results/nico_fer_trials.csv \
  --save-images results/images
```

Without `--dry-run`, provide the serial port:

```bash
python pipeline/nico_fer_live.py \
  --checkpoint checkpoints/best_loss_model.pth \
  --participant P001 \
  --camera 0 \
  --show \
  --port /dev/ttyACM0 \
  --out results/nico_fer_trials.csv
```

Keyboard controls in the trial window:

```text
0 neutral
1 happiness
2 sadness
3 surprise
4 fear
5 disgust
6 anger
SPACE capture trial
n send neutral/reset
q quit
```

## Analysis utilities

After training, these scripts can be used for diagnostics:

```bash
python evaluate_checkpoint.py --checkpoint checkpoints/best_model.pth --test_root data/separated_test_dataset
python compare_checkpoints.py
python analysis.py --checkpoint_path outputs/final_reference_s42/best_model.pth --method gradcam --mode aggregate
python export_train_predictions.py --checkpoint_path outputs/final_reference_s42/best_model.pth
python create_class5_pools.py --input_csv outputs/train_group_analysis/train_predictions_grouped.csv --target_classes 5,6
```
