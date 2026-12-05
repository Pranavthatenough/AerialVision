"""Optional: fine-tune YOLOv8 on the vehicle-only VisDrone dataset.

COCO-pretrained YOLOv8 has never seen top-down drone imagery and has no "van"
or "tricycle" class, so fine-tuning on VisDrone is the single biggest accuracy
improvement available. A GPU is strongly recommended (CPU training of even
yolov8n for a few epochs takes many hours on 6,471 training images).

Usage:
    python scripts/prepare_dataset.py
    python scripts/train.py --model yolov8s.pt --epochs 50 --imgsz 1024 --batch 8
    # then set model.weights in config.yaml to the printed best.pt path
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detection.detector import resolve_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/visdrone_vehicles/data.yaml")
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--project", default=str(Path("models/runs").resolve()),
                    help="absolute path; Ultralytics nests relative paths under runs/detect/")
    ap.add_argument("--name", default="visdrone_vehicles")
    ap.add_argument("--fraction", type=float, default=1.0, help="train on a fraction of data (quick tests)")
    ap.add_argument("--close-mosaic", type=int, default=10, help="disable mosaic for the last N epochs")
    ap.add_argument("--no-val", action="store_true", help="skip per-epoch validation (faster on CPU)")
    a = ap.parse_args()

    if not Path(a.data).exists():
        sys.exit(f"{a.data} not found. Run scripts/prepare_dataset.py first.")
    from ultralytics import YOLO

    device = resolve_device(a.device)
    print(f"Training {a.model} on {a.data} using device={device}")
    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=device,
                workers=a.workers, project=a.project, name=a.name, fraction=a.fraction,
                close_mosaic=a.close_mosaic, patience=20, plots=True, val=not a.no_val)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"\nBest weights: {best}\nSet `model.weights: {best}` in config.yaml to use them.")


if __name__ == "__main__":
    main()
