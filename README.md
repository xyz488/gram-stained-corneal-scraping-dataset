# Gram-Stained Corneal Scraping Bacterial Detection (YOLOv9-c Baseline)

Reproducible training, evaluation, and sample-inference code for the **Gram-stained corneal scraping microscopy bacterial detection dataset** collected at **Tianjin Medical University Eye Hospital** (Tianjin, China).

This repository accompanies the manuscript and the public Figshare dataset release, reproducing the YOLOv9-c baseline experiments reported in **Tables 5 and 6** (formerly Tables 4 and 5 prior to adding the annotation-consistency table).

---

## Data Source and Dataset Summary

- **Clinical source:** Tianjin Medical University Eye Hospital (de-identified with release-specific pseudonyms `P0001`–`P0070`).
- **Original images:** 763 Gram-stained corneal scraping microscopy images (`2,736 × 1,824` pixels) from 70 patients.
- **Annotations:** 18,129 initial physician boxes and **18,032** final expert-reviewed boxes across three bacterial morphology classes:
  - `G-B` (Gram-negative bacilli): 3,849 boxes (YOLO ID `0` / COCO ID `1`)
  - `G+B` (Gram-positive bacilli): 4,013 boxes (YOLO ID `1` / COCO ID `2`)
  - `G+C` (Gram-positive cocci): 10,170 boxes (YOLO ID `2` / COCO ID `3`)
- **Tiled dataset:** 15,372 non-empty `640 × 640` tiles (31,584 tile-level box instances).

### Tiling Specification
All 763 original `2,736 × 1,824` images were partitioned using a **`320 × 320` source crop**, a **`224`-pixel stride** (96-pixel / 30% overlap), and **edge clamping** without zero-padding (clamping the final column to `x0 = 2,416` px and final row to `y0 = 1,504` px), forming a `12 × 8` zero-based grid (`c = 0–11`, `r = 0–7`). Only bounding boxes **fully contained** within each crop were retained (partially truncated boxes were excluded rather than clipped), and crops containing no fully contained annotation were omitted (0 empty tiles), explaining why some `_c{col}_r{row}` indices are absent from the released filenames (e.g., `GPC029_c5_r2.jpg`). Each retained `320 × 320` crop was upsampled 2× to **`640 × 640` pixels** to prevent numerical instability (NaN losses) caused by extremely small cocci in native `640 × 640` crops.

---

## Input Image Mode (Tiles vs. Full Images)

**All training and evaluation runs for both Table 5 (Experiment 1) and Table 6 (Experiment 2) used `640 × 640` upsampled tiles rather than full-resolution original images:**

| Table / Experiment | Split Unit | Training Input | Evaluation Input | Dataset YAML |
|---|---|---|---|---|
| **Table 5 (Experiment 1)** | Individual image | 11,293 tiles (`640 × 640`) | Val: 3,000 tiles; Test: 1,079 tiles (`640 × 640`) | `configs/dataset_image_level_tiled.yaml` |
| **Table 6 (Experiment 2)** | Patient (0 overlap) | 13,772 tiles (`640 × 640`, 56 patients) | Val: 1,600 tiles (`640 × 640`, 14 patients) | `configs/dataset_patient_level_tiled.yaml` |

---

## Repository Structure

```text
.
├── bacteria_train.py                  # Configurable YOLOv9-c training wrapper (train_dual.py)
├── val_bacteria.py                    # Configurable validation evaluation wrapper (val_dual.py)
├── test_bacteria.py                   # Configurable test-set evaluation wrapper (val_dual.py)
├── sample_predict.py                  # Configurable qualitative tile inference script
├── configs/
│   ├── dataset_image_level_tiled.yaml     # Experiment 1 (Table 5) dataset config
│   ├── dataset_patient_level_tiled.yaml   # Experiment 2 (Table 6) dataset config
│   └── hyp.bacteria.yaml                  # Shared YOLOv9-c hyperparameters
├── Training and evaluation commands.md    # Quick-reference command sheet
├── train_dual.py / val_dual.py / detect_dual.py
├── models/ & utils/
└── requirements.txt
```

---

## Setup

1. **Install dependencies** (Python ≥ 3.10, PyTorch with CUDA):
   ```bash
   pip install -r requirements.txt
   ```
2. **Download and extract the Figshare dataset** following `00_README_FIRST_Extraction_Instructions.txt`.
3. **Configure dataset paths** by updating the `path:` field in:
   - `configs/dataset_image_level_tiled.yaml` → `<FIGSHARE_ROOT>/Experiment_1_Image_Level/Dataset_tiled`
   - `configs/dataset_patient_level_tiled.yaml` → `<FIGSHARE_ROOT>/Experiment_2_Patient_Level/Dataset_tiled`
4. **Download official YOLOv9-c pretrained weights** (`yolov9-c-converted.pt` or `yolov9-c.pt`) from the [YOLOv9 Releases](https://github.com/WongKinYiu/yolov9/releases) into the repository root (or pass any custom path via `--weights`).
   > **Note:** Fine-tuned `best.pt` checkpoints are not bundled in this repository. Run `bacteria_train.py` first to produce `runs/train/<run_name>/weights/best.pt`, then pass that checkpoint path via `--weights` to `val_bacteria.py`, `test_bacteria.py`, or `sample_predict.py`.

---



## Clinical Scope and Out-of-Distribution Warning

> **Important:** Models trained solely on this three-class bacterial dataset (`G-B`, `G+B`, `G+C`) include neither non-bacterial pathogen classes, an abstain/out-of-distribution option, nor bacteria-free negative training tiles. Any detection exceeding the confidence threshold can only be assigned one of the three bacterial labels; consequently, non-bacterial structures—such as fungal hyphae, *Acanthamoeba* cysts, or staining/cellular artifacts in bacteria-free fields—may trigger false-positive bacterial predictions. **Models trained on this dataset must not be used as a bacterial versus fungal discriminator or to rule out non-bacterial keratitis**, especially in primary hospitals and regions where filamentous fungal keratitis is prevalent. All outputs must be interpreted by qualified clinicians alongside clinical findings and standard microbiological examinations (culture, KOH wet mount, and *in vivo* confocal microscopy).

---

## License and Acknowledgments

- Built upon the official [YOLOv9](https://github.com/WongKinYiu/yolov9) codebase (GPL-3.0; see `LICENSE.md`).
- Clinical data collection and expert microbiological annotation were conducted at **Tianjin Medical University Eye Hospital**.
