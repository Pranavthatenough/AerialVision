"""Build a synthetic-camera-motion tracking sequence from ONE real VisDrone-DET image.

A crop window slides across a real high-resolution aerial image, simulating a slow
drone pan. Because the motion is known exactly, every annotated vehicle gets an exact
ground-truth track. The output uses the VisDrone-MOT layout, so scripts/evaluate.py mot
can score it directly, and an .mp4 is also written for the dashboard.

What this is / is not:
  * IS a controlled test of real YOLO detections + ByteTrack identity preservation
    under apparent motion, with exact ground truth.
  * IS NOT VisDrone-MOT. The vehicles themselves are static (only the camera moves),
    and there is no occlusion or real motion blur. Results here do not substitute for
    evaluation on VisDrone2019-MOT.

    python scripts/make_pan_sequence.py --image data/raw/VisDrone2019-DET-val/images/XXXX.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.detection.class_mapping import visdrone_raw_to_category  # noqa: E402


def pick_image(det_root: Path, min_w: int, min_h: int) -> Path:
    best, best_n = None, -1
    for ann in sorted((det_root / "annotations").glob("*.txt")):
        rows = [l.split(",") for l in ann.read_text().splitlines() if l.strip()]
        n = sum(1 for r in rows if int(r[4]) == 1 and visdrone_raw_to_category(int(r[5])) in ("car", "van", "truck", "bus"))
        img = det_root / "images" / f"{ann.stem}.jpg"
        if n > best_n:
            h, w = cv2.imread(str(img)).shape[:2]
            if w >= min_w and h >= min_h:
                best, best_n = img, n
    if best is None:
        sys.exit("no image large enough")
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-root", default="data/raw/VisDrone2019-DET-val")
    ap.add_argument("--image", default=None, help="defaults to the val image with most 4-wheel vehicles that fits the crop")
    ap.add_argument("--out", default="data/samples/pan_mot")
    ap.add_argument("--crop", type=int, nargs=2, default=[1280, 720])
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--fps", type=int, default=15)
    a = ap.parse_args()

    det_root = Path(a.det_root)
    cw, ch = a.crop
    img_path = Path(a.image) if a.image else pick_image(det_root, cw + 200, ch + 100)
    img = cv2.imread(str(img_path))
    H, W = img.shape[:2]
    if W < cw or H < ch:
        sys.exit(f"image {W}x{H} smaller than crop {cw}x{ch}")
    ann = det_root / "annotations" / f"{img_path.stem}.txt"
    raw = np.array([[int(float(v)) for v in l.split(",")[:8]] for l in ann.read_text().splitlines() if l.strip()])

    seq_name = f"pan_{img_path.stem}"
    out = Path(a.out)
    seq_dir = out / "sequences" / seq_name
    seq_dir.mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    video_path = Path("data/samples") / f"{seq_name}.mp4"
    vw = cv2.VideoWriter(str(video_path.with_suffix(".raw.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (cw, ch))

    # smooth diagonal pan with a gentle ease-in/out
    t = (1 - np.cos(np.linspace(0, np.pi, a.frames))) / 2
    xs = (t * (W - cw)).round().astype(int)
    ys = (t * (H - ch)).round().astype(int)
    lines = []
    for f, (x0, y0) in enumerate(zip(xs, ys), 1):
        crop = img[y0:y0 + ch, x0:x0 + cw]
        cv2.imwrite(str(seq_dir / f"{f:07d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        vw.write(crop)
        for tid, (bx, by, bw, bh, score, cat, trunc, occ) in enumerate(raw, 1):
            x1, y1 = max(bx - x0, 0), max(by - y0, 0)
            x2, y2 = min(bx + bw - x0, cw), min(by + bh - y0, ch)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            lines.append(f"{f},{tid},{x1},{y1},{x2 - x1},{y2 - y1},{score},{cat},{trunc},{occ}")
    vw.release()
    (out / "annotations" / f"{seq_name}.txt").write_text("\n".join(lines) + "\n")

    import shutil
    import subprocess

    raw_v = video_path.with_suffix(".raw.mp4")
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_v), "-c:v", "libx264", "-preset",
                        "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(video_path)], check=True)
        raw_v.unlink()
    else:
        raw_v.rename(video_path)
    print(f"source image: {img_path} ({W}x{H}), {a.frames} frames of {cw}x{ch}")
    print(f"MOT layout:   {out}  (sequence {seq_name})")
    print(f"video:        {video_path}")


if __name__ == "__main__":
    main()
