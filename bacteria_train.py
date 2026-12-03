#!/usr/bin/env python3
"""Configurable YOLOv9-c training wrapper for corneal bacterial detection.

Both Experiment 1 (Table 6, image-level split) and Experiment 2 (Table 6,
patient-level split) train on 640x640 upsampled tiles using `train_dual.py`.
All dataset, model, hyperparameter, and checkpoint paths are configurable via
command-line flags.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train YOLOv9-c on 640x640 tiled Gram-stained corneal bacteria images."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="configs/dataset_image_level_tiled.yaml",
        help="Path to dataset YAML (e.g., configs/dataset_image_level_tiled.yaml or configs/dataset_patient_level_tiled.yaml).",
    )
    parser.add_argument(
        "--cfg",
        type=str,
        default="models/detect/yolov9-c.yaml",
        help="Path to YOLOv9 model architecture YAML.",
    )
    parser.add_argument(
        "--hyp",
        type=str,
        default="configs/hyp.bacteria.yaml",
        help="Path to hyperparameter YAML.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolov9-c-converted.pt",
        help="Initial pretrained weights path (e.g., yolov9-c-converted.pt for Exp 1 or yolov9-c.pt for Exp 2; pass '' to train from scratch).",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Input tile image size (pixels).")
    parser.add_argument("--batch-size", type=int, default=8, help="Total batch size.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device(s), e.g., '0' or 'cpu'.")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--optimizer", type=str, default="AdamW", choices=["SGD", "Adam", "AdamW", "LION"])
    parser.add_argument("--cos-lr", action="store_true", default=True, help="Use cosine LR scheduler (enabled by default).")
    parser.add_argument("--no-cos-lr", action="store_false", dest="cos_lr", help="Disable cosine LR scheduler.")
    parser.add_argument("--cache", type=str, nargs="?", const="ram", default=None, help="Cache images in 'ram' or 'disk'.")
    parser.add_argument("--patience", type=int, default=100, help="EarlyStopping patience (epochs).")
    parser.add_argument("--close-mosaic", type=int, default=0, help="Disable mosaic for final N epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument("--project", type=str, default="runs/train", help="Output project directory.")
    parser.add_argument("--name", type=str, default="bacteria_yolov9c", help="Run name (outputs saved to <project>/<name>/weights/best.pt).")
    parser.add_argument("--exist-ok", action="store_true", help="Allow overwriting existing run directory.")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if not Path(args.data).is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {args.data}")
    if not Path(args.hyp).is_file():
        raise FileNotFoundError(f"Hyperparameter configuration not found: {args.hyp}")

    from train_dual import main as train_dual_main, parse_opt

    # Construct clean argv for train_dual.parse_opt() so defaults remain intact
    forwarded = [
        sys.argv[0],
        "--data", args.data,
        "--cfg", args.cfg,
        "--hyp", args.hyp,
        "--weights", args.weights,
        "--imgsz", str(args.imgsz),
        "--batch-size", str(args.batch_size),
        "--epochs", str(args.epochs),
        "--device", args.device,
        "--workers", str(args.workers),
        "--optimizer", args.optimizer,
        "--patience", str(args.patience),
        "--close-mosaic", str(args.close_mosaic),
        "--seed", str(args.seed),
        "--project", args.project,
        "--name", args.name,
    ]
    if args.cos_lr:
        forwarded.append("--cos-lr")
    if args.cache:
        forwarded.extend(["--cache", args.cache])
    if args.exist_ok:
        forwarded.append("--exist-ok")

    sys.argv = forwarded
    opt = parse_opt()
    train_dual_main(opt)


if __name__ == "__main__":
    main()
