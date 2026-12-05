"""Shared fixtures: a contour-based fake detector and synthetic drone-like videos.

The fake detector finds solid coloured rectangles on a grey background, so the
tests can exercise tracking -> counting -> GeoJSON end to end with a KNOWN
ground truth, independent of YOLO weights.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.detection.detector import Detections  # noqa: E402

BG = 90
# BGR colour -> category, so the fake detector can "classify"
COLOR_TO_CAT: Dict[Tuple[int, int, int], str] = {
    (255, 0, 0): "car",
    (0, 0, 255): "truck",
    (0, 255, 0): "bus",
}


class ColorBoxDetector:
    """Detects solid-colour rectangles. Mimics VehicleDetector.detect()."""

    device = "fake"

    def detect(self, frame: np.ndarray) -> Detections:
        boxes, confs, cats = [], [], []
        for color, cat in COLOR_TO_CAT.items():
            mask = cv2.inRange(frame, np.array(color) - 30, np.array(color) + 30)
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if area < 30:
                    continue
                boxes.append([x, y, x + w, y + h])
                confs.append(0.9)
                cats.append(cat)
        return Detections(np.array(boxes, np.float32).reshape(-1, 4), np.array(confs),
                          np.zeros(len(cats)), cats)


def make_video(path: Path, objects: List[dict], n_frames: int = 60, size=(640, 360), fps: int = 15) -> Path:
    """objects: [{color, start:(x,y), vel:(dx,dy), wh:(w,h), frames:(a,b) optional, hidden:(a,b) optional}]"""
    W, H = size
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in range(n_frames):
        img = np.full((H, W, 3), BG, np.uint8)
        for o in objects:
            a, b = o.get("frames", (0, n_frames))
            if not a <= f < b:
                continue
            ha, hb = o.get("hidden", (-1, -1))
            if ha <= f < hb:
                continue
            x = int(o["start"][0] + o["vel"][0] * (f - a))
            y = int(o["start"][1] + o["vel"][1] * (f - a))
            w, h = o["wh"]
            cv2.rectangle(img, (x, y), (x + w, y + h), o["color"], -1)
        wr.write(img)
    wr.release()
    return path


@pytest.fixture
def cfg():
    return load_config(None, {"video": {"h264": False}, "tracking": {"min_track_frames": 3},
                              "counting": {"entry_debounce_frames": 2}})


@pytest.fixture
def fake_detector():
    return ColorBoxDetector()
