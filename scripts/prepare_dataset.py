"""Convert VisDrone2019-DET (and optionally -MOT) to a vehicle-only YOLO dataset.

Expected raw layout (unzipped official archives, see README "Dataset"):

    data/raw/VisDrone2019-DET-train/{images,annotations}/
    data/raw/VisDrone2019-DET-val/{images,annotations}/
    data/raw/VisDrone2019-DET-test-dev/{images,annotations}/   (optional)
    data/raw/VisDrone2019-MOT-val/{sequences,annotations}/     (optional, for tracking eval)

VisDrone-DET annotation line:
    bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion
    * score 0 = ignored box (region to be ignored in evaluation)
    * object_category 0 = ignored region, 11 = others

Output (YOLO format, one .txt per image, normalized cx cy w h):

    data/processed/visdrone_vehicles/images/{train,val,test}/*.jpg  (symlinks or copies)
    data/processed/visdrone_vehicles/labels/{train,val,test}/*.txt
    data/processed/visdrone_vehicles/data.yaml

Only motorised vehicles are kept (car, van, truck, bus, motorcycle, tricycle).
Pedestrians, people, bicycles, ignored regions and "others" are dropped.

Usage:
    python scripts/prepare_dataset.py --raw data/raw --out data/processed/visdrone_vehicles
    python scripts/prepare_dataset.py --stats-only     # just print class statistics
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import yaml  # noqa: E402

from src.detection.class_mapping import (  # noqa: E402
    VEHICLE_CATEGORIES, VISDRONE_RAW_CLASSES, VISDRONE_RAW_TO_TRAIN_ID,
)

SPLITS = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val", "test": "VisDrone2019-DET-test-dev"}


def parse_det_line(line: str):
    parts = [p for p in line.strip().split(",") if p != ""]
    if len(parts) < 6:
        return None
    x, y, w, h, score, cat = (int(float(v)) for v in parts[:6])
    return x, y, w, h, score, cat


def convert_split(split_dir: Path, out_root: Path, split: str, copy: bool, min_size: int) -> Counter:
    img_dir, ann_dir = split_dir / "images", split_dir / "annotations"
    if not img_dir.is_dir() or not ann_dir.is_dir():
        raise FileNotFoundError(f"{split_dir} must contain images/ and annotations/")
    out_img = out_root / "images" / split
    out_lbl = out_root / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    images = sorted(img_dir.glob("*.jpg"))
    for k, img_path in enumerate(images, 1):
        ann_path = ann_dir / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        if img is None:
            stats["unreadable_images"] += 1
            continue
        H, W = img.shape[:2]
        lines = []
        if ann_path.exists():
            for raw in ann_path.read_text().splitlines():
                rec = parse_det_line(raw)
                if rec is None:
                    continue
                x, y, w, h, score, cat = rec
                stats[f"raw:{VISDRONE_RAW_CLASSES.get(cat, cat)}"] += 1
                if score == 0 or cat not in VISDRONE_RAW_TO_TRAIN_ID:
                    continue
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(W, x + w), min(H, y + h)
                if x2 - x1 < min_size or y2 - y1 < min_size:
                    stats["dropped_tiny"] += 1
                    continue
                cid = VISDRONE_RAW_TO_TRAIN_ID[cat]
                stats[f"kept:{VEHICLE_CATEGORIES[cid]}"] += 1
                lines.append(f"{cid} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        (out_lbl / f"{img_path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        dst = out_img / img_path.name
        if not dst.exists():
            if copy:
                shutil.copy2(img_path, dst)
            else:
                try:
                    os.symlink(img_path.resolve(), dst)
                except OSError:  # e.g. Windows without developer mode
                    shutil.copy2(img_path, dst)
        stats["images"] += 1
        if k % 500 == 0:
            print(f"  {split}: {k}/{len(images)} images")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/visdrone_vehicles")
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    ap.add_argument("--min-size", type=int, default=2, help="drop boxes smaller than N px")
    ap.add_argument("--stats-only", action="store_true")
    a = ap.parse_args()

    raw, out = Path(a.raw), Path(a.out)
    found = {s: raw / d for s, d in SPLITS.items() if (raw / d).is_dir()}
    if "val" not in found:
        sys.exit(f"Could not find {SPLITS['val']} under {raw}. Download and unzip it first (see README).")
    if "train" not in found:
        print(f"WARNING: {SPLITS['train']} not found -> building an EVALUATION-ONLY dataset "
              "(train points at val; do not train on it).")
    if a.stats_only:
        import tempfile
        out = Path(tempfile.mkdtemp(prefix="aerialvision_stats_"))
    for split, d in found.items():
        print(f"Converting {split} from {d} ...")
        st = convert_split(d, out, split, a.copy, a.min_size)
        print(f"  images: {st['images']}")
        for k in sorted(st):
            if k.startswith(("raw:", "kept:")) or k in ("dropped_tiny", "unreadable_images"):
                print(f"    {k:28s} {st[k]}")
    if a.stats_only:
        shutil.rmtree(out, ignore_errors=True)
        return
    data_yaml = {
        "path": str(out.resolve()),
        "train": "images/train" if "train" in found else "images/val",
        "val": "images/val",
        **({"test": "images/test"} if "test" in found else {}),
        "names": {i: n for i, n in enumerate(VEHICLE_CATEGORIES)},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    print(f"Wrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
