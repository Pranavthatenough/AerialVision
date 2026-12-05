"""GeoJSON export in two explicitly labelled coordinate modes.

MODE A - image space (default)
    Coordinates are NORMALIZED IMAGE COORDINATES: x = u / width, y = v / height,
    origin at the top-left pixel corner, y pointing DOWN. They are not degrees,
    not metres, and not GPS. GeoJSON (RFC 7946) formally assumes WGS84, so we:
      * add a top-level foreign member ``"aerialvision"`` stating the coordinate
        space, and
      * repeat ``coordinate_space = "image_normalized"`` in every feature.
    A GIS tool will happily draw these near (0, 0) off the coast of Africa;
    that placement is meaningless and the metadata says so.

MODE B - georeferenced
    Region polygons are transformed with a GCP homography
    (:mod:`src.spatial.georeferencing`) to true WGS84 lon/lat (EPSG:4326).
    Only available when the user supplies GCPs; we never invent coordinates.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from shapely.geometry import Polygon, mapping
from shapely.geometry.polygon import orient

from src.detection.class_mapping import VEHICLE_CATEGORIES
from src.spatial.region_manager import RegionManager

IMAGE_SPACE_NOTE = (
    "Coordinates are normalized image coordinates (x=u/width, y=v/height, origin top-left, "
    "y down). They are NOT geographic coordinates."
)


def build_feature_collection(
    regions: RegionManager,
    summary: Dict[str, Any],
    video_id: str,
    mode: str = "image",
    georef: Any = None,
    processing_timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    if mode not in ("image", "georeferenced"):
        raise ValueError("mode must be 'image' or 'georeferenced'")
    if mode == "georeferenced" and georef is None:
        raise ValueError("georeferenced mode requires a Georeferencer (ground control points)")
    ts = processing_timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
    frame_size = (regions.width, regions.height)
    features: List[Dict[str, Any]] = []
    area_m2: Dict[str, float] = {}
    for reg in regions.regions:
        stats = summary.get("regions", {}).get(reg.region_id, {})
        if mode == "image":
            geom: Polygon = reg.polygon_norm
            coord_space = "image_normalized"
        else:
            geom = georef.polygon_to_wgs84(reg.polygon_px, frame_size)
            coord_space = "WGS84"
            area_m2[reg.region_id] = _area_m2(geom, georef)
        if not geom.is_valid or geom.is_empty:
            raise ValueError(f"region {reg.region_id}: invalid geometry, refusing to export")
        geom = orient(geom, sign=1.0)  # RFC 7946 right-hand rule (CCW exterior)

        uniq = int(stats.get("unique_vehicle_count", 0))
        props: Dict[str, Any] = {
            "region_id": reg.region_id,
            "region_name": reg.name,
            "unique_vehicle_count": uniq,
            "region_entry_count": int(stats.get("region_entry_count", 0)),
            **{f"{c}_count": int(stats.get(f"{c}_count", 0)) for c in VEHICLE_CATEGORIES},
            "total_detections": int(stats.get("total_detections", 0)),
            "area_fraction_of_frame": round(reg.polygon_norm.area, 6),
            "video_id": video_id,
            "processing_timestamp": ts,
            "coordinate_space": coord_space,
        }
        if mode == "georeferenced":
            props["area_m2"] = round(area_m2[reg.region_id], 2)
            props["unique_vehicles_per_km2"] = (
                round(uniq / (area_m2[reg.region_id] / 1e6), 2) if area_m2[reg.region_id] > 0 else None
            )
        features.append({"type": "Feature", "properties": props, "geometry": _round(mapping(geom))})

    fc: Dict[str, Any] = {"type": "FeatureCollection", "features": features}
    meta: Dict[str, Any] = {
        "coordinate_space": "image_normalized" if mode == "image" else "WGS84",
        "crs": None if mode == "image" else "EPSG:4326",
        "frame_width_px": regions.width,
        "frame_height_px": regions.height,
        "counting_definitions": {
            "unique_vehicle_count": "distinct tracking IDs that were ever (debounced) inside the region",
            "region_entry_count": "number of times any vehicle entered the region; re-entries count again",
            "total_detections": "track-frame observations whose bottom-center fell inside the region",
        },
        "video_unique_vehicles": int(summary.get("unique_vehicles", 0)),
    }
    if mode == "image":
        meta["note"] = IMAGE_SPACE_NOTE
    else:
        meta["georeferencing"] = georef.report()
    fc["aerialvision"] = meta  # RFC 7946 section 6.1 foreign member
    return fc


def save_geojson(fc: Dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fc, indent=2))
    return path


def validate_geojson(path_or_fc: str | Path | Dict[str, Any]) -> Dict[str, Any]:
    """Structural + geometric validation. Re-reads the file with GeoPandas so we know
    real GIS tooling can open it. Raises ValueError on any problem."""
    import geopandas as gpd
    from shapely.geometry import shape

    if isinstance(path_or_fc, dict):
        fc = path_or_fc
        gdf = gpd.GeoDataFrame.from_features(fc["features"])
    else:
        fc = json.loads(Path(path_or_fc).read_text())
        gdf = gpd.read_file(path_or_fc)
    if fc.get("type") != "FeatureCollection":
        raise ValueError("top-level type must be FeatureCollection")
    for i, f in enumerate(fc.get("features", [])):
        if f.get("type") != "Feature" or f.get("geometry", {}).get("type") != "Polygon":
            raise ValueError(f"feature {i}: must be a Polygon Feature")
        ring = f["geometry"]["coordinates"][0]
        if ring[0] != ring[-1] or len(ring) < 4:
            raise ValueError(f"feature {i}: exterior ring must be closed with >= 4 positions")
        g = shape(f["geometry"])
        if not g.is_valid:
            raise ValueError(f"feature {i}: invalid polygon")
        if not g.exterior.is_ccw:
            raise ValueError(f"feature {i}: exterior ring must be counter-clockwise (RFC 7946)")
        for k in ("region_id", "unique_vehicle_count", "region_entry_count"):
            if k not in f.get("properties", {}):
                raise ValueError(f"feature {i}: missing property {k}")
    if fc.get("aerialvision", {}).get("coordinate_space") == "WGS84":
        b = gdf.total_bounds
        if not (-180 <= b[0] <= b[2] <= 180 and -90 <= b[1] <= b[3] <= 90):
            raise ValueError("WGS84 coordinates out of range")
    return {"n_features": len(gdf), "all_valid": bool(gdf.is_valid.all()), "bounds": [float(x) for x in gdf.total_bounds]}


def _area_m2(geom_wgs84: Polygon, georef: Any) -> float:
    import shapely

    return float(shapely.transform(geom_wgs84, lambda c: np.column_stack(georef._to_local.transform(c[:, 0], c[:, 1]))).area)


def _round(geom: Dict[str, Any], nd: int = 8) -> Dict[str, Any]:
    geom = dict(geom)
    geom["coordinates"] = [[[round(x, nd), round(y, nd)] for x, y in ring] for ring in geom["coordinates"]]
    return geom
