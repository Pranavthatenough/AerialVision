"""Phase 3: detection only (no tracking) on images, an image folder, or a video.

Writes annotated images and a CSV of every vehicle detection.

    python scripts/detect.py --source data/samples/frame.jpg
    python scripts/detect.py --source data/raw/VisDrone2019-DET-val/images --limit 20
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.detection.detector import VehicleDetector  # noqa: E402
from src.pipeline import IMAGE_EXTS, FrameSource  # noqa: E402
from src.visualization.annotator import FrameAnnotator  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--out", default="outputs/detections")
    ap.add_argument("--limit", type=int, default=None, help="max images/frames")
    a = ap.parse_args()

    cfg = load_config(a.config)
    det = VehicleDetector.from_config(cfg, weights=a.weights, conf=a.conf)
    print(f"Model classes used -> categories: { {det.names[k]: v for k, v in det.class_map.items()} }")
    print(f"Device: {det.device}")
    src = Path(a.source)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if src.is_file() and src.suffix.lower() in IMAGE_EXTS:
        items = [(src.stem, cv2.imread(str(src)))]
    else:
        fs = FrameSource(src)
        items = ((f"{src.stem}_{i:06d}", f) for i, f in fs.frames())
    ann = FrameAnnotator()
    rows, n, t0 = [], 0, time.perf_counter()
    for name, frame in items:
        if a.limit and n >= a.limit:
            break
        if frame is None:
            print(f"skip unreadable {name}")
            continue
        d = det.detect(frame)
        for r in d.to_records():
            rows.append({"image": name, **r})
        ann.draw_detections(frame, d.xyxy, d.category, d.conf)
        cv2.imwrite(str(out / f"{name}_det.jpg"), frame)
        n += 1
        print(f"{name}: {len(d)} vehicles {dict(pd.Series(d.category).value_counts()) if len(d) else ''}")
    dt = time.perf_counter() - t0
    pd.DataFrame(rows).to_csv(out / "detections.csv", index=False)
    print(f"\n{n} images in {dt:.1f}s ({n / max(dt, 1e-6):.2f} img/s). Results in {out}/")


if __name__ == "__main__":
    main()
