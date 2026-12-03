#!/usr/bin/env python3
"""Sample qualitative tile inference script with configurable CLI paths.

Randomly samples up to `--n-per-class` 640x640 tiles per collection prefix
(`GNB`, `GPB`, `GPC`) from `--source`, runs YOLOv9-c inference with `--weights`,
and saves visualized predictions to `--out`.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

PREFIX = {"GNB": "G-B", "GPB": "G+B", "GPC": "G+C"}
COLORS = {"G-B": (0, 0, 255), "G+B": (0, 255, 0), "G+C": (255, 0, 0)}  # BGR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run qualitative YOLOv9-c inference on sampled 640x640 tiles."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Directory of 640x640 tile images, e.g., /path/to/Experiment_1_Image_Level/Dataset_tiled/test/images.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to trained checkpoint, e.g., runs/train/exp1_image_level/weights/best.pt.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("configs/dataset_image_level_tiled.yaml"),
        help="Path to dataset YAML (default: configs/dataset_image_level_tiled.yaml).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/sample_detection"),
        help="Output directory for annotated sample images.",
    )
    parser.add_argument("--device", type=str, default="0", help="CUDA device(s), e.g., '0' or 'cpu'.")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="Confidence threshold for visualization.")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections per tile.")
    parser.add_argument("--n-per-class", type=int, default=10, help="Number of tiles sampled per class prefix.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    parser.add_argument("--fp16", action="store_true", help="Use FP16 half precision on CUDA.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    random.seed(args.seed)

    if not args.source.is_dir():
        raise FileNotFoundError(f"Source image directory not found: {args.source}")
    if not args.weights.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.weights}")
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {args.data}")

    import cv2
    import numpy as np
    import torch

    from models.common import DetectMultiBackend
    from utils.general import non_max_suppression, scale_boxes
    from utils.torch_utils import select_device

    device = select_device(args.device)
    use_fp16 = args.fp16 and device.type != "cpu"
    model = DetectMultiBackend(str(args.weights), device=device, dnn=False, data=str(args.data), fp16=use_fp16)
    names = model.names

    args.out.mkdir(parents=True, exist_ok=True)

    selected = []
    for prefix, cls_name in PREFIX.items():
        files = sorted(args.source.glob(f"{prefix}*.jpg"))
        picked = random.sample(files, min(args.n_per_class, len(files)))
        for f in picked:
            selected.append((f, cls_name))
        print(f"{cls_name}: sampled {len(picked)} of {len(files)} tiles")

    for f, _ in selected:
        im0 = cv2.imread(str(f))
        if im0 is None:
            print(f"Skipping unreadable image: {f}")
            continue
        im = im0[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
        im = np.ascontiguousarray(im)
        im = torch.from_numpy(im).to(device)
        im = im.half() if model.fp16 else im.float()
        im /= 255.0
        im = im[None]

        with torch.no_grad():
            pred = model(im)[0][1]
        pred = non_max_suppression(
            pred, conf_thres=args.conf_thres, iou_thres=args.iou_thres, max_det=args.max_det
        )

        for det in pred:
            if len(det):
                det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()
                for *xyxy, _conf, cls in det.tolist():
                    x1, y1, x2, y2 = map(int, xyxy)
                    name = names[int(cls)]
                    color = COLORS.get(name, (255, 255, 255))
                    cv2.rectangle(im0, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        im0, name, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                    )

        cv2.imwrite(str(args.out / f"{f.stem}.jpg"), im0)

    print(f"Done -> {args.out}")


if __name__ == "__main__":
    main()
