"""Phase 1 environment check. Run this first on any machine:

    python scripts/check_env.py            # report only
    python scripts/check_env.py --yolo     # also download yolov8n.pt and run one inference

Prints Python / OS / disk / RAM, PyTorch + CUDA/MPS status, and the versions of
every required package. Exits non-zero if anything required is missing.
"""
from __future__ import annotations

import argparse
import importlib
import platform
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["torch", "torchvision", "ultralytics", "cv2", "numpy", "pandas", "shapely", "geopandas",
            "pyproj", "matplotlib", "streamlit", "yaml", "lap", "motmetrics", "pytest"]


def ok(msg: str) -> None:
    print(f"  [OK]   {msg}")


def bad(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", action="store_true", help="download yolov8n.pt and run a test inference")
    a = ap.parse_args()
    failures = 0

    print("System")
    v = sys.version_info
    (ok if v >= (3, 9) else bad)(f"Python {platform.python_version()} ({sys.executable})")
    failures += v < (3, 9)
    ok(f"OS {platform.system()} {platform.release()} ({platform.machine()})")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    (ok if in_venv else bad)("virtual environment active" if in_venv else "NOT in a virtual environment")
    free = shutil.disk_usage(ROOT).free / 1e9
    (ok if free > 20 else bad)(f"{free:.1f} GB free disk (VisDrone DET+MOT needs ~20 GB unpacked)")
    try:
        import psutil  # optional

        ok(f"{psutil.virtual_memory().total / 1e9:.1f} GB RAM")
    except ImportError:
        pass
    ok(f"ffmpeg {'found' if shutil.which('ffmpeg') else 'NOT found (annotated video will not play in browsers)'}")

    print("\nPackages")
    for name in REQUIRED:
        try:
            m = importlib.import_module(name)
            ok(f"{name} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            bad(f"{name}: {e.__class__.__name__}: {e}")
            failures += 1

    print("\nAccelerator")
    try:
        import torch

        if torch.cuda.is_available():
            ok(f"CUDA {torch.version.cuda} · {torch.cuda.get_device_name(0)} · "
               f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            ok("Apple MPS available")
        else:
            ok("No GPU detected - CPU inference (works, slower)")
    except Exception as e:  # noqa: BLE001
        bad(f"torch: {e}")

    if a.yolo and failures == 0:
        print("\nYOLOv8 smoke test")
        import cv2
        import ultralytics
        from ultralytics import YOLO

        weights = ROOT / "models" / "yolov8n.pt"
        model = YOLO(str(weights) if weights.exists() else "yolov8n.pt")
        if not weights.exists() and Path("yolov8n.pt").exists():
            weights.parent.mkdir(exist_ok=True)
            shutil.move("yolov8n.pt", weights)
        img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
        t = time.perf_counter()
        r = model.predict(img, imgsz=640, verbose=False)[0]
        dt = time.perf_counter() - t
        names = [model.names[int(c)] for c in r.boxes.cls]
        ok(f"inference OK in {dt:.2f}s: {len(names)} objects {sorted(set(names))}")

    print("\n" + ("All checks passed." if failures == 0 else f"{failures} problem(s) found."))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
