"""Frame annotation with OpenCV: regions, boxes, IDs, trails and a stats panel."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.spatial.region_manager import RegionManager

# BGR colours per category (colour-blind friendly-ish, high contrast on aerial imagery)
CATEGORY_COLORS: Dict[str, Tuple[int, int, int]] = {
    "car": (255, 191, 0),        # deep sky blue
    "van": (0, 215, 255),        # gold
    "truck": (60, 76, 231),      # red
    "bus": (180, 105, 255),      # pink
    "motorcycle": (113, 204, 46),  # green
    "tricycle": (226, 173, 93),  # steel blue
}
REGION_PALETTE = [(255, 255, 255), (0, 255, 255), (255, 0, 255), (0, 165, 255),
                  (255, 255, 0), (147, 20, 255), (0, 255, 127), (203, 192, 255)]


def _id_color(tid: int) -> Tuple[int, int, int]:
    rng = np.random.default_rng(int(tid) * 7919)
    return tuple(int(c) for c in rng.integers(80, 255, 3))


def _label(img: np.ndarray, text: str, org: Tuple[int, int], color: Tuple[int, int, int],
           scale: float, thick: int) -> None:
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    y = max(th + base, y)
    cv2.rectangle(img, (x, y - th - base - 2), (x + tw + 4, y + 2), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(img, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0) if lum > 140 else (255, 255, 255), thick, cv2.LINE_AA)


class FrameAnnotator:
    def __init__(self, regions: Optional[RegionManager] = None, show_conf: bool = True,
                 show_trails: bool = True, region_alpha: float = 0.12) -> None:
        self.regions = regions
        self.show_conf = show_conf
        self.show_trails = show_trails
        self.region_alpha = region_alpha

    def _scale(self, img: np.ndarray) -> Tuple[float, int]:
        s = max(0.4, min(img.shape[:2]) / 1100)
        return s, max(1, int(round(s * 2)))

    def draw_regions(self, img: np.ndarray, live: Optional[Dict] = None) -> None:
        if self.regions is None:
            return
        scale, thick = self._scale(img)
        overlay = img.copy()
        for i, reg in enumerate(self.regions.regions):
            pts = np.asarray(reg.polygon_px.exterior.coords, np.int32)
            col = REGION_PALETTE[i % len(REGION_PALETTE)]
            cv2.fillPoly(overlay, [pts], col)
        cv2.addWeighted(overlay, self.region_alpha, img, 1 - self.region_alpha, 0, dst=img)
        for i, reg in enumerate(self.regions.regions):
            pts = np.asarray(reg.polygon_px.exterior.coords, np.int32)
            col = REGION_PALETTE[i % len(REGION_PALETTE)]
            cv2.polylines(img, [pts], True, col, thick + 1, cv2.LINE_AA)
            minx, miny = int(reg.polygon_px.bounds[0]), int(reg.polygon_px.bounds[1])
            txt = f"{reg.region_id} {reg.name}"
            if live:
                txt += (f" | uniq {live['unique_per_region'].get(reg.region_id, 0)}"
                        f" | entries {live['entries_per_region'].get(reg.region_id, 0)}")
            _label(img, txt, (minx + 6, miny + int(28 * scale) + 6), col, scale * 0.6, thick)

    def draw_tracks(self, img: np.ndarray, xyxy: np.ndarray, track_ids: Sequence[int],
                    categories: Sequence[str], confs: Sequence[float],
                    trails: Optional[Dict[int, List[Tuple[int, int]]]] = None) -> None:
        scale, thick = self._scale(img)
        for box, tid, cat, conf in zip(xyxy, track_ids, categories, confs):
            x1, y1, x2, y2 = (int(v) for v in box)
            col = CATEGORY_COLORS.get(cat, (200, 200, 200))
            if self.show_trails and trails and int(tid) in trails and len(trails[int(tid)]) > 1:
                pts = np.asarray(trails[int(tid)], np.int32)
                tcol = _id_color(int(tid))
                for k in range(1, len(pts)):
                    w = max(1, int(thick * (k / len(pts)) * 2))
                    cv2.line(img, tuple(pts[k - 1]), tuple(pts[k]), tcol, w, cv2.LINE_AA)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)
            cv2.circle(img, ((x1 + x2) // 2, y2), max(2, thick + 1), (0, 0, 255), -1)  # anchor
            txt = f"#{int(tid)} {cat}" + (f" {conf:.2f}" if self.show_conf else "")
            _label(img, txt, (x1, y1 - 2), col, scale * 0.5, max(1, thick - 1))

    def draw_detections(self, img: np.ndarray, xyxy: np.ndarray, categories: Sequence[str],
                        confs: Sequence[float]) -> None:
        """Detection-only view (no IDs) used by the Phase 3 detection script."""
        scale, thick = self._scale(img)
        for box, cat, conf in zip(xyxy, categories, confs):
            x1, y1, x2, y2 = (int(v) for v in box)
            col = CATEGORY_COLORS.get(cat, (200, 200, 200))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)
            _label(img, f"{cat} {conf:.2f}", (x1, y1 - 2), col, scale * 0.5, max(1, thick - 1))

    def draw_panel(self, img: np.ndarray, lines: List[str]) -> None:
        scale, thick = self._scale(img)
        fs = scale * 0.6
        lh = int(30 * scale) + 4
        w = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)[0][0] for l in lines) + 20
        h = lh * len(lines) + 12
        x0, y0 = img.shape[1] - w - 10, 10
        sub = img[y0:y0 + h, x0:x0 + w]
        if sub.size:
            img[y0:y0 + h, x0:x0 + w] = (sub * 0.35).astype(np.uint8)
        for i, l in enumerate(lines):
            cv2.putText(img, l, (x0 + 10, y0 + lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (255, 255, 255), thick, cv2.LINE_AA)
