# YOLOv9-c Baseline Code for Gram-Stained Corneal Scraping Bacterial Detection

This repository provides the reproducible training, evaluation, and sample-inference code for the YOLOv9-c baseline experiments reported in **Tables 5 and 6** of the manuscript (previously Tables 4 and 5 prior to adding the annotation-consistency table). A standalone quick-reference command sheet is also provided in `Training and evaluation commands.md`.

## Input Image Mode (Tiles vs. Full Images)

**All training and evaluation runs for both Table 5 (Experiment 1, image-level split) and Table 6 (Experiment 2, patient-level split) used 640 × 640 upsampled tiles rather than full-resolution original images:**

| Table / Experiment | Split Unit | Training Input | Evaluation Input | Dataset YAML |
|---|---|---|---|---|
| **Table 5 (Experiment 1)** | Individual image | 11,293 tiles (`640 × 640`) | Val: 3,000 tiles; Test: 1,079 tiles (`640 × 640`) | `configs/dataset_image_level_tiled.yaml` |
| **Table 6 (Experiment 2)** | Patient (0 overlap) | 13,772 tiles (`640 × 640`, 56 patients) | Val: 1,600 tiles (`640 × 640`, 14 patients) | `configs/dataset_patient_level_tiled.yaml` |

Each tile was generated from the 2,736 × 1,824 original images using a 320 × 320 source crop, a 224-pixel stride (30% overlap), and edge clamping without zero-padding, retaining only fully contained boxes and omitting empty crops, followed by 2× upsampling to 640 × 640 pixels.

## Setup

1. Install dependencies (Python ≥ 3.10, PyTorch with CUDA):
   ```bash
   pip install -r requirements.txt
   ```
2. Download and extract the Figshare dataset release following `00_README_FIRST_Extraction_Instructions.txt`.
3. Update the `path:` field in the two dataset YAML files so they point to your extracted `Dataset_tiled` directories:
   - `configs/dataset_image_level_tiled.yaml` → `<FIGSHARE_ROOT>/Experiment_1_Image_Level/Dataset_tiled`
   - `configs/dataset_patient_level_tiled.yaml` → `<FIGSHARE_ROOT>/Experiment_2_Patient_Level/Dataset_tiled`
4. Download the official YOLOv9-c pretrained weights (`yolov9-c-converted.pt` or `yolov9-c.pt`) from the [YOLOv9 release](https://github.com/WongKinYiu/yolov9/releases) into the repository root (or pass any custom path via `--weights`).
   *Note: Fine-tuned `best.pt` checkpoints are not distributed in this repository; run `bacteria_train.py` first to generate `runs/train/<run_name>/weights/best.pt`, and then pass that path via `--weights` to `val_bacteria.py`, `test_bacteria.py`, or `sample_predict.py`.*

## Exact Commands for Table 5 (Experiment 1: Image-Level Split on Tiles)

### 1. Training
```bash
python bacteria_train.py \
  --data configs/dataset_image_level_tiled.yaml \
  --cfg models/detect/yolov9-c.yaml \
  --hyp configs/hyp.bacteria.yaml \
  --weights yolov9-c-converted.pt \
  --imgsz 640 \
  --batch-size 8 \
  --epochs 100 \
  --optimizer AdamW \
  --cos-lr \
  --workers 4 \
  --seed 42 \
  --device 0 \
  --project runs/train \
  --name exp1_image_level_yolov9c
```
A completed training run writes its best checkpoint to:
`runs/train/exp1_image_level_yolov9c/weights/best.pt`

### 2. Evaluation (Validation and Test Tiles)
Pass the `weights/best.pt` produced by training via `--weights` and the dataset YAML via `--data`:

```bash
# Validation split (3,000 tiles)
python val_bacteria.py \
  --data configs/dataset_image_level_tiled.yaml \
  --weights runs/train/exp1_image_level_yolov9c/weights/best.pt \
  --task val \
  --imgsz 640 \
  --batch-size 8 \
  --conf-thres 0.001 \
  --iou-thres 0.7 \
  --device 0 \
  --name exp1_image_level_val

# Test split (1,079 tiles)
python test_bacteria.py \
  --data configs/dataset_image_level_tiled.yaml \
  --weights runs/train/exp1_image_level_yolov9c/weights/best.pt \
  --imgsz 640 \
  --batch-size 8 \
  --conf-thres 0.001 \
  --iou-thres 0.7 \
  --device 0 \
  --name exp1_image_level_test
```

*(For qualitative confusion-matrix or operating-point inspection at `conf=0.25, iou=0.45`, pass `--conf-thres 0.25 --iou-thres 0.45 --save-txt --save-conf`.)*

## Exact Commands for Table 6 (Experiment 2: Patient-Level Split on Tiles)

### 1. Training
```bash
python bacteria_train.py \
  --data configs/dataset_patient_level_tiled.yaml \
  --cfg models/detect/yolov9-c.yaml \
  --hyp configs/hyp.bacteria.yaml \
  --weights yolov9-c.pt \
  --imgsz 640 \
  --batch-size 8 \
  --epochs 100 \
  --optimizer AdamW \
  --cos-lr \
  --cache ram \
  --workers 8 \
  --seed 42 \
  --device 0 \
  --project runs/train \
  --name exp2_patient_level_yolov9c
```
The best checkpoint is saved to:
`runs/train/exp2_patient_level_yolov9c/weights/best.pt`

### 2. Evaluation (Patient-Independent Validation Tiles, 1,600 Tiles / 14 Patients)
```bash
python val_bacteria.py \
  --data configs/dataset_patient_level_tiled.yaml \
  --weights runs/train/exp2_patient_level_yolov9c/weights/best.pt \
  --task val \
  --imgsz 640 \
  --batch-size 4 \
  --conf-thres 0.001 \
  --iou-thres 0.7 \
  --half \
  --device 0 \
  --name exp2_patient_level_val
```

## Sample Qualitative Inference (`sample_predict.py`)

All paths in `sample_predict.py` are configurable via command-line arguments. For example, using the `weights/best.pt` produced by a fresh Experiment 1 run:

```bash
python sample_predict.py \
  --source /path/to/Experiment_1_Image_Level/Dataset_tiled/test/images \
  --weights runs/train/exp1_image_level_yolov9c/weights/best.pt \
  --data configs/dataset_image_level_tiled.yaml \
  --out runs/sample_detection \
  --conf-thres 0.25 \
  --iou-thres 0.45 \
  --n-per-class 10 \
  --device 0
```

## Equivalent Direct `train_dual.py` / `val_dual.py` Invocations

`bacteria_train.py`, `val_bacteria.py`, and `test_bacteria.py` are thin, configurable wrappers around `train_dual.py` and `val_dual.py`. You can also invoke `train_dual.py` and `val_dual.py` directly with the exact same `--data`, `--cfg`, `--hyp`, and `--weights` flags.

## License

Built upon the official [YOLOv9](https://github.com/WongKinYiu/yolov9) codebase (GPL-3.0, see `LICENSE.md`).
