"""Image -> WGS84 georeferencing with a ground-plane homography.

Pixel coordinates are NOT geographic coordinates. To produce real lon/lat we
need ground control points (GCPs): pixels whose true location is known (from a
survey, a satellite basemap, or the drone's own telemetry).

Method
------
1. Pick a local metric CRS (the UTM zone containing the GCPs) so the fit is done
   in metres, not degrees (degrees are not isotropic: 1 deg lon != 1 deg lat).
2. Fit a 3x3 homography H mapping pixel (u, v) -> UTM (E, N) by least squares
   over all GCPs (>= 4, not collinear).
3. Report the reprojection RMSE in metres so the user can judge quality.
4. Transform points/polygons pixel -> UTM -> WGS84 (EPSG:4326).

Assumptions (documented, not hidden):
* The ground is approximately planar within the frame.
* The camera is static for the clip (a hovering drone). A moving drone needs a
  per-frame homography (e.g. via feature matching) - out of scope for the MVP.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import yaml
from pyproj import CRS, Transformer
from shapely.geometry import Polygon
from shapely.validation import explain_validity


@dataclass
class GCP:
    u: float
    v: float
    lon: float
    lat: float


def utm_crs_for(lon: float, lat: float) -> CRS:
    zone = int((lon + 180) // 6) + 1
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


class Georeferencer:
    def __init__(
        self, gcps: Sequence[GCP], image_size: Tuple[int, int] | None = None,
        max_rmse_m: float | None = 5.0,
    ) -> None:
        if len(gcps) < 4:
            raise ValueError(f"Homography needs at least 4 ground control points, got {len(gcps)}")
        self.gcps = list(gcps)
        self.image_size = image_size  # (w, h) the GCP pixels refer to
        px = np.array([[g.u, g.v] for g in gcps], dtype=np.float64)
        ll = np.array([[g.lon, g.lat] for g in gcps], dtype=np.float64)
        if not ((-180 <= ll[:, 0]) & (ll[:, 0] <= 180) & (-90 <= ll[:, 1]) & (ll[:, 1] <= 90)).all():
            raise ValueError("GCP lon/lat out of range (expected lon in [-180,180], lat in [-90,90])")
        if _collinear(px) or _collinear(ll):
            raise ValueError("GCPs are (nearly) collinear; spread them across the frame")

        self.crs_local = utm_crs_for(float(ll[:, 0].mean()), float(ll[:, 1].mean()))
        self._to_local = Transformer.from_crs("EPSG:4326", self.crs_local, always_xy=True)
        self._to_wgs84 = Transformer.from_crs(self.crs_local, "EPSG:4326", always_xy=True)
        en = np.column_stack(self._to_local.transform(ll[:, 0], ll[:, 1]))

        self._origin = en.mean(axis=0)  # centre metres for numerical conditioning
        self.H = _fit_homography(px, en - self._origin)
        pred = self._apply_h(px) + self._origin
        self.residuals_m = np.linalg.norm(pred - en, axis=1)
        self.rmse_m = float(np.sqrt(np.mean(self.residuals_m ** 2)))
        self.max_rmse_m = max_rmse_m
        self.warning = None
        if max_rmse_m is not None and self.rmse_m > max_rmse_m:
            self.warning = (f"GCP reprojection RMSE is {self.rmse_m:.2f} m (> {max_rmse_m} m). "
                            "Check GCPs; georeferenced output may be inaccurate.")

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_file(cls, path: str | Path, **kw: Any) -> "Georeferencer":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"GCP file not found: {path}")
        text = path.read_text()
        data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
        return cls.from_dict(data, **kw)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], **kw: Any) -> "Georeferencer":
        try:
            gcps = [GCP(float(p["pixel"][0]), float(p["pixel"][1]),
                        float(p["lonlat"][0]), float(p["lonlat"][1])) for p in data["points"]]
        except (KeyError, IndexError, TypeError) as e:
            raise ValueError("GCP config must be {points: [{pixel: [u, v], lonlat: [lon, lat]}, ...]}") from e
        size = None
        if data.get("image_width") and data.get("image_height"):
            size = (int(data["image_width"]), int(data["image_height"]))
        kw.setdefault("max_rmse_m", data.get("max_rmse_m", 5.0))
        return cls(gcps, image_size=size, **kw)

    # ------------------------------------------------------------- transforms
    def _apply_h(self, px: np.ndarray) -> np.ndarray:
        px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        hom = np.column_stack([px, np.ones(len(px))]) @ self.H.T
        w = hom[:, 2]
        if np.any(np.abs(w) < 1e-12) or np.any(np.sign(w) != np.sign(w[0])):
            raise ValueError("Point lies on/behind the homography horizon; cannot georeference it")
        return hom[:, :2] / w[:, None]

    def _scale_px(self, px: np.ndarray, frame_size: Tuple[int, int] | None) -> np.ndarray:
        if frame_size is None or self.image_size is None or tuple(frame_size) == tuple(self.image_size):
            return px
        sx = self.image_size[0] / frame_size[0]
        sy = self.image_size[1] / frame_size[1]
        return px * np.array([sx, sy])

    def pixel_to_lonlat(self, px: np.ndarray, frame_size: Tuple[int, int] | None = None) -> np.ndarray:
        px = self._scale_px(np.asarray(px, dtype=np.float64).reshape(-1, 2), frame_size)
        en = self._apply_h(px) + self._origin
        lon, lat = self._to_wgs84.transform(en[:, 0], en[:, 1])
        return np.column_stack([lon, lat])

    def polygon_to_wgs84(self, poly_px: Polygon, frame_size: Tuple[int, int] | None = None,
                         densify: int = 8) -> Polygon:
        """Transform a pixel polygon. Edges are densified so the result stays faithful
        after the (slightly non-linear) UTM -> WGS84 step."""
        coords = np.asarray(poly_px.exterior.coords)[:-1]
        dense: List[np.ndarray] = []
        for a, b in zip(coords, np.roll(coords, -1, axis=0)):
            t = np.linspace(0, 1, densify, endpoint=False)[:, None]
            dense.append(a + (b - a) * t)
        out = Polygon(self.pixel_to_lonlat(np.vstack(dense), frame_size))
        if not out.is_valid:
            raise ValueError(f"Georeferenced polygon is invalid: {explain_validity(out)}")
        return out

    def report(self) -> Dict[str, Any]:
        return {
            "method": "planar homography (pixel -> UTM -> WGS84)",
            "n_gcps": len(self.gcps),
            "local_crs": self.crs_local.to_string(),
            "rmse_m": round(self.rmse_m, 3),
            "max_residual_m": round(float(self.residuals_m.max()), 3),
            "warning": self.warning,
        }


def _collinear(pts: np.ndarray, tol: float = 1e-9) -> bool:
    c = pts - pts.mean(axis=0)
    s = np.linalg.svd(c, compute_uv=False)
    return s[-1] <= tol * max(1.0, s[0]) or s[-1] / max(s[0], 1e-300) < 1e-6


def _fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Normalized DLT least-squares homography (Hartley & Zisserman). No OpenCV needed."""
    def norm(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        m = p.mean(axis=0)
        d = np.sqrt(((p - m) ** 2).sum(axis=1)).mean()
        s = np.sqrt(2) / d if d > 0 else 1.0
        T = np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
        ph = np.column_stack([p, np.ones(len(p))]) @ T.T
        return ph[:, :2], T

    s, Ts = norm(src)
    d, Td = norm(dst)
    A = []
    for (x, y), (u, v) in zip(s, d):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]
