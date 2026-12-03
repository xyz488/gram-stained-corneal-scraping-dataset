#!/usr/bin/env python3
"""Configurable YOLOv9-c validation-set evaluation wrapper.

Evaluates a trained checkpoint (e.g., `runs/train/<run_name>/weights/best.pt`)
on the validation tiles defined by `--data` using `val_dual.py`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate YOLOv9-c on validation tiles (Table 5 val or Table 6 patient-level val)."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="configs/dataset_patient_level_tiled.yaml",
        help="Path to dataset YAML (e.g., configs/dataset_image_level_tiled.yaml or configs/dataset_patient_level_tiled.yaml).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to trained checkpoint, e.g., runs/train/exp2_patient_level/weights/best.pt.",
    )
    parser.add_argument("--task", type=str, default="val", choices=["val", "test"], help="Dataset split to evaluate.")
    parser.add_argument("--batch-size", type=int, default=4, help="Evaluation batch size.")
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation tile size (pixels).")
    parser.add_argument("--conf-thres", type=float, default=0.001, help="Confidence threshold (0.001 for standard mAP evaluation).")
    parser.add_argument("--iou-thres", type=float, default=0.7, help="NMS IoU threshold.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device(s), e.g., '0' or 'cpu'.")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--half", action="store_true", help="Use FP16 half-precision inference.")
    parser.add_argument("--save-txt", action="store_true", help="Save predicted boxes to *.txt.")
    parser.add_argument("--save-conf", action="store_true", help="Save confidences in --save-txt labels.")
    parser.add_argument("--project", type=str, default="runs/val", help="Output project directory.")
    parser.add_argument("--name", type=str, default="bacteria_val", help="Evaluation run name.")
    parser.add_argument("--exist-ok", action="store_true", help="Allow overwriting existing output directory.")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if not Path(args.data).is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {args.data}")
    if not Path(args.weights).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.weights}")

    from val_dual import main as val_dual_main, parse_opt

    forwarded = [
        sys.argv[0],
        "--data", args.data,
        "--weights", args.weights,
        "--task", args.task,
        "--batch-size", str(args.batch_size),
        "--imgsz", str(args.imgsz),
        "--conf-thres", str(args.conf_thres),
        "--iou-thres", str(args.iou_thres),
        "--device", args.device,
        "--workers", str(args.workers),
        "--verbose",
        "--project", args.project,
        "--name", args.name,
    ]
    if args.half:
        forwarded.append("--half")
    if args.save_txt:
        forwarded.append("--save-txt")
    if args.save_conf:
        forwarded.append("--save-conf")
    if args.exist_ok:
        forwarded.append("--exist-ok")

    sys.argv = forwarded
    opt = parse_opt()
    val_dual_main(opt)


if __name__ == "__main__":
    main()
