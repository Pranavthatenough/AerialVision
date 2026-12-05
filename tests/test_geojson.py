"""GeoJSON validity (both modes) and coordinate transformation accuracy."""
import json

import numpy as np
import pytest
from pyproj import Transformer

from src.geojson.exporter import build_feature_collection, save_geojson, validate_geojson
from src.spatial.georeferencing import GCP, Georeferencer, utm_crs_for
from src.spatial.region_manager import RegionManager, grid_regions_norm
from src.spatial.vehicle_counter import VehicleCounter

W, H = 1920, 1080
LON0, LAT0 = 8.5400, 47.3770


def _summary(region_ids):
    c = VehicleCounter(region_ids, 1, 1)
    for f in range(5):
        c.update(f, f / 30, [1, 2], ["car", "bus"], [region_ids[0], region_ids[-1]])
    return c.summary()


def _perspective_gcps(n=6, seed=0):
    """GCPs generated from a KNOWN perspective homography in UTM metres."""
    utm = utm_crs_for(LON0, LAT0)
    to_utm = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    to_ll = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)
    e0, n0 = to_utm.transform(LON0, LAT0)
    Htrue = np.array([[0.11, 0.01, 0.0], [0.004, -0.12, 0.0], [2e-5, 1e-5, 1.0]])  # pixel -> local metres
    rng = np.random.default_rng(seed)
    px = np.vstack([[[0, 0], [W, 0], [W, H], [0, H]], rng.uniform([0, 0], [W, H], (n - 4, 2))])
    hom = np.column_stack([px, np.ones(len(px))]) @ Htrue.T
    en = hom[:, :2] / hom[:, 2:] + [e0, n0]
    lon, lat = to_ll.transform(en[:, 0], en[:, 1])
    return [GCP(u, v, lo, la) for (u, v), lo, la in zip(px, lon, lat)], Htrue, (to_ll, e0, n0)


def test_image_space_geojson_is_valid_and_labelled(tmp_path):
    rm = RegionManager(grid_regions_norm(2, 2), W, H)
    fc = build_feature_collection(rm, _summary(rm.ids), "clip01", "image")
    p = save_geojson(fc, tmp_path / "out.geojson")
    v = validate_geojson(p)
    assert v["n_features"] == 4 and v["all_valid"]
    assert fc["aerialvision"]["coordinate_space"] == "image_normalized"
    assert "NOT geographic" in fc["aerialvision"]["note"]
    f0 = fc["features"][0]
    assert f0["properties"]["coordinate_space"] == "image_normalized"
    for k in ["region_id", "region_name", "unique_vehicle_count", "region_entry_count", "car_count",
              "van_count", "truck_count", "bus_count", "total_detections", "video_id", "processing_timestamp"]:
        assert k in f0["properties"]
    assert f0["properties"]["car_count"] == 1
    xs = np.array(f0["geometry"]["coordinates"][0])
    assert xs.min() >= 0 and xs.max() <= 1
    assert json.loads(p.read_text())["type"] == "FeatureCollection"


def test_homography_recovers_known_transform():
    gcps, Htrue, (to_ll, e0, n0) = _perspective_gcps(8)
    g = Georeferencer(gcps)
    assert g.rmse_m < 1e-3
    test_px = np.array([[123.0, 456.0], [1500.0, 900.0], [960.0, 540.0]])
    hom = np.column_stack([test_px, np.ones(3)]) @ Htrue.T
    lon, lat = to_ll.transform(hom[:, 0] / hom[:, 2] + e0, hom[:, 1] / hom[:, 2] + n0)
    np.testing.assert_allclose(g.pixel_to_lonlat(test_px), np.column_stack([lon, lat]), atol=1e-8)


def test_frame_size_rescaling():
    gcps, _, _ = _perspective_gcps(6)
    g = Georeferencer(gcps, image_size=(W, H))
    a = g.pixel_to_lonlat([[W / 2, H / 2]])
    b = g.pixel_to_lonlat([[W / 4, H / 4]], frame_size=(W // 2, H // 2))  # same physical point
    np.testing.assert_allclose(a, b, atol=1e-10)


def test_georeferenced_geojson_valid(tmp_path):
    gcps, _, _ = _perspective_gcps(6)
    g = Georeferencer(gcps)
    rm = RegionManager(grid_regions_norm(2, 2), W, H)
    fc = build_feature_collection(rm, _summary(rm.ids), "clip01", "georeferenced", g)
    v = validate_geojson(save_geojson(fc, tmp_path / "geo.geojson"))
    assert v["all_valid"]
    lon_min, lat_min, lon_max, lat_max = v["bounds"]
    assert 8.5 < lon_min < lon_max < 8.6 and 47.3 < lat_min < lat_max < 47.4
    assert fc["aerialvision"]["crs"] == "EPSG:4326"
    areas = [f["properties"]["area_m2"] for f in fc["features"]]
    assert all(a > 0 for a in areas)
    # grid cells tile the frame: their areas must sum to the full-frame area
    full = RegionManager(grid_regions_norm(1, 1), W, H)
    full_fc = build_feature_collection(full, _summary(full.ids), "x", "georeferenced", g)
    assert sum(areas) == pytest.approx(full_fc["features"][0]["properties"]["area_m2"], rel=1e-3)


@pytest.mark.parametrize("pts", [
    [(0, 0, 8.54, 47.37), (100, 0, 8.55, 47.37), (0, 100, 8.54, 47.38)],                 # 3 points
    [(0, 0, 8.54, 47.37), (10, 10, 8.541, 47.371), (20, 20, 8.542, 47.372), (30, 30, 8.543, 47.373)],  # collinear
    [(0, 0, 200, 47.37), (100, 0, 8.55, 47.37), (0, 100, 8.54, 47.38), (100, 100, 8.55, 47.38)],  # bad lon
])
def test_bad_gcps_rejected(pts):
    with pytest.raises(ValueError):
        Georeferencer([GCP(*p) for p in pts])


def test_georeferenced_without_gcps_refused():
    rm = RegionManager(grid_regions_norm(1, 1), W, H)
    with pytest.raises(ValueError):
        build_feature_collection(rm, _summary(rm.ids), "x", "georeferenced", None)


def test_validator_catches_broken_ring():
    bad = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {
        "region_id": "R1", "unique_vehicle_count": 0, "region_entry_count": 0},
        "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1]]]}}]}
    with pytest.raises(ValueError):
        validate_geojson(bad)


def test_example_gcp_file_loads():
    from pathlib import Path

    g = Georeferencer.from_file(Path(__file__).resolve().parents[1] / "configs" / "gcp_example.yaml")
    assert g.image_size == (1920, 1080)
    assert g.rmse_m < 5
