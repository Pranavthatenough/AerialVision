"""Spatial regions in image space.

Regions are defined in *normalized* image coordinates (0..1, origin top-left,
x to the right, y down) so the same config works for any video resolution.
They are converted to pixel polygons once the frame size is known.

Two ways to define regions:
* ``grid``: rows x cols equal rectangles (2x2 gives Upper Left ... Lower Right).
* ``polygons``: any number of custom polygons, e.g. one per road or lane.

A point is assigned to the FIRST region (in config order) that contains it, so
overlapping polygons are allowed but have a deterministic priority.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from shapely import prepared
from shapely.geometry import Point, Polygon, box


@dataclass
class Region:
    region_id: str
    name: str
    polygon_norm: Polygon   # normalized image coordinates
    polygon_px: Polygon     # pixel coordinates

    @property
    def area_px(self) -> float:
        return float(self.polygon_px.area)


def _grid_name(r: int, c: int, rows: int, cols: int) -> str:
    if rows == 2 and cols == 2:
        return [["Upper Left", "Upper Right"], ["Lower Left", "Lower Right"]][r][c]
    if rows == 1 and cols == 1:
        return "Full Frame"
    return f"Row {r + 1} Col {c + 1}"


def grid_regions_norm(rows: int, cols: int) -> List[Dict[str, Any]]:
    if rows < 1 or cols < 1:
        raise ValueError("grid rows and cols must be >= 1")
    specs, k = [], 1
    for r in range(rows):
        for c in range(cols):
            specs.append({
                "id": f"R{k}",
                "name": _grid_name(r, c, rows, cols),
                "points": list(box(c / cols, r / rows, (c + 1) / cols, (r + 1) / rows).exterior.coords)[:-1],
            })
            k += 1
    return specs


class RegionManager:
    def __init__(self, specs: Sequence[Dict[str, Any]], frame_width: int, frame_height: int) -> None:
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame size must be positive")
        if not specs:
            raise ValueError("at least one region is required")
        self.width, self.height = int(frame_width), int(frame_height)
        self.regions: List[Region] = []
        seen = set()
        for i, spec in enumerate(specs):
            rid = str(spec.get("id") or f"R{i + 1}")
            if rid in seen:
                raise ValueError(f"duplicate region id {rid}")
            seen.add(rid)
            pts = np.asarray(spec.get("points", []), dtype=float)
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
                raise ValueError(f"region {rid}: need >= 3 (x, y) points")
            if spec.get("units", "normalized") == "pixel":
                pts = pts / np.array([self.width, self.height])
            if (pts < -1e-9).any() or (pts > 1 + 1e-9).any():
                raise ValueError(f"region {rid}: normalized coordinates must be within [0, 1]")
            poly_n = Polygon(pts)
            if not poly_n.is_valid or poly_n.area <= 0:
                raise ValueError(f"region {rid}: polygon is invalid (self-intersecting or zero area)")
            poly_px = Polygon(pts * np.array([self.width, self.height]))
            self.regions.append(Region(rid, str(spec.get("name") or rid), poly_n, poly_px))
        self._prepared = [prepared.prep(r.polygon_px) for r in self.regions]
        # Points exactly on a shared edge (e.g. grid lines, or y == height for the
        # bottom row) must still land somewhere, so we test "covers", not "contains".

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], frame_width: int, frame_height: int) -> "RegionManager":
        rcfg = cfg.get("regions", {}) or {}
        mode = rcfg.get("mode", "grid")
        if mode == "grid":
            g = rcfg.get("grid", {}) or {}
            specs = grid_regions_norm(int(g.get("rows", 2)), int(g.get("cols", 2)))
        elif mode == "polygons":
            specs = rcfg.get("polygons") or []
        else:
            raise ValueError(f"unknown regions.mode '{mode}' (expected 'grid' or 'polygons')")
        return cls(specs, frame_width, frame_height)

    @property
    def ids(self) -> List[str]:
        return [r.region_id for r in self.regions]

    def get(self, region_id: str) -> Region:
        for r in self.regions:
            if r.region_id == region_id:
                return r
        raise KeyError(region_id)

    def assign_point(self, x: float, y: float) -> Optional[str]:
        p = Point(float(x), float(y))
        for reg, prep in zip(self.regions, self._prepared):
            if prep.covers(p):
                return reg.region_id
        return None

    def assign_points(self, points: np.ndarray) -> List[Optional[str]]:
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        return [self.assign_point(x, y) for x, y in points]
