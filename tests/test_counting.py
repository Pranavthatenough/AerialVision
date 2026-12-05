"""Regions and counting: assignment, unique counts, entries, transitions, debounce."""
import pytest

from src.spatial.region_manager import RegionManager, grid_regions_norm
from src.spatial.vehicle_counter import VehicleCounter

W, H = 1000, 600


@pytest.fixture
def grid():
    return RegionManager(grid_regions_norm(2, 2), W, H)


# ------------------------------------------------------------------ regions
def test_grid_names_and_ids(grid):
    assert grid.ids == ["R1", "R2", "R3", "R4"]
    assert [r.name for r in grid.regions] == ["Upper Left", "Upper Right", "Lower Left", "Lower Right"]


@pytest.mark.parametrize("pt,expected", [
    ((100, 100), "R1"), ((900, 100), "R2"), ((100, 500), "R3"), ((900, 500), "R4"),
    ((500, 300), "R1"),   # exact shared corner -> first region in order
    ((999, 600), "R4"),   # bottom edge (bottom-center of a box touching frame bottom)
    ((1200, 100), None),  # outside frame
])
def test_point_assignment(grid, pt, expected):
    assert grid.assign_point(*pt) == expected


def test_custom_polygons_and_pixels():
    specs = [{"id": "A", "name": "road", "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]},
             {"id": "B", "units": "pixel", "points": [[600, 300], [900, 300], [900, 500]]}]
    rm = RegionManager(specs, W, H)
    assert rm.assign_point(200, 200) == "A"
    assert rm.assign_point(850, 350) == "B"
    assert rm.assign_point(50, 580) is None  # outside every polygon


@pytest.mark.parametrize("pts", [
    [[0, 0], [1, 1], [1, 0], [0, 1]],        # bow-tie (self intersecting)
    [[0, 0], [0.5, 0.5]],                     # too few points
    [[0, 0], [1.5, 0], [1, 1]],               # out of normalized range
])
def test_invalid_polygons_rejected(pts):
    with pytest.raises(ValueError):
        RegionManager([{"id": "X", "points": pts}], W, H)


def test_duplicate_ids_and_bad_mode():
    with pytest.raises(ValueError):
        RegionManager([{"id": "A", "points": [[0, 0], [1, 0], [1, 1]]}] * 2, W, H)
    with pytest.raises(ValueError):
        RegionManager.from_config({"regions": {"mode": "hexagons"}}, W, H)


# ----------------------------------------------------------------- counting
def feed(counter, track_regions, cat="car"):
    """track_regions: list over frames of {track_id: region_id}"""
    for f, frame in enumerate(track_regions):
        ids = list(frame)
        counter.update(f, f / 30, ids, [cat] * len(ids), [frame[i] for i in ids])


def test_100_frames_is_one_vehicle():
    c = VehicleCounter(["R1", "R2"], entry_debounce_frames=3, min_track_frames=3)
    feed(c, [{7: "R1"}] * 100)
    s = c.summary()
    assert s["unique_vehicles"] == 1
    assert s["regions"]["R1"]["unique_vehicle_count"] == 1
    assert s["regions"]["R1"]["region_entry_count"] == 1
    assert s["regions"]["R1"]["total_detections"] == 100
    assert s["class_counts"]["car"] == 1


def test_vehicle_moving_between_regions():
    c = VehicleCounter(["R1", "R2"], 3, 3)
    feed(c, [{1: "R1"}] * 10 + [{1: "R2"}] * 10)
    s = c.summary()
    assert s["unique_vehicles"] == 1                                  # MODE 1 global
    assert s["regions"]["R1"]["unique_vehicle_count"] == 1           # visited both
    assert s["regions"]["R2"]["unique_vehicle_count"] == 1
    ev = c.entry_events()
    assert [(e["region_id"], e["from_region"]) for e in ev] == [("R1", None), ("R2", "R1")]


def test_reentry_counts_again_but_unique_does_not():
    c = VehicleCounter(["R1", "R2"], 3, 3)
    feed(c, [{1: "R1"}] * 5 + [{1: "R2"}] * 5 + [{1: "R1"}] * 5)
    s = c.summary()
    assert s["regions"]["R1"]["region_entry_count"] == 2
    assert s["regions"]["R1"]["unique_vehicle_count"] == 1


def test_leaving_monitored_area_and_returning():
    c = VehicleCounter(["R1"], 2, 3)
    feed(c, [{1: "R1"}] * 4 + [{1: None}] * 4 + [{1: "R1"}] * 4)
    assert c.summary()["regions"]["R1"]["region_entry_count"] == 2


def test_boundary_jitter_is_debounced():
    c = VehicleCounter(["R1", "R2"], 3, 3)
    jitter = [{1: "R1"}] * 5 + [{1: "R2"}, {1: "R1"}] * 10 + [{1: "R1"}] * 5
    feed(c, jitter)
    s = c.summary()
    assert s["regions"]["R1"]["region_entry_count"] == 1
    assert s["regions"]["R2"]["region_entry_count"] == 0
    assert s["regions"]["R2"]["unique_vehicle_count"] == 0


def test_short_tracks_are_noise():
    c = VehicleCounter(["R1"], 1, 5)
    feed(c, [{1: "R1", 2: "R1"}] * 2 + [{1: "R1"}] * 10)  # track 2 lives 2 frames
    s = c.summary()
    assert s["unique_vehicles"] == 1
    assert s["tracks_filtered_as_noise"] == 1
    assert s["regions"]["R1"]["region_entry_count"] == 1


def test_many_vehicles_and_classes():
    c = VehicleCounter(["R1", "R2"], 2, 2)
    for f in range(10):
        c.update(f, 0, [1, 2, 3], ["car", "bus", "truck"], ["R1", "R1", "R2"])
    s = c.summary()
    assert s["unique_vehicles"] == 3
    assert s["regions"]["R1"]["car_count"] == 1 and s["regions"]["R1"]["bus_count"] == 1
    assert s["regions"]["R2"]["truck_count"] == 1
    assert sum(s["class_counts"].values()) == 3


def test_class_vote_smooths_flicker():
    c = VehicleCounter(["R1"], 1, 1)
    for f in range(9):
        c.update(f, 0, [1], ["van" if f % 3 else "car"], ["R1"])
    assert c.summary()["class_counts"]["van"] == 1
    assert c.summary()["class_counts"]["car"] == 0


def test_mismatched_lengths_rejected():
    c = VehicleCounter(["R1"])
    with pytest.raises(ValueError):
        c.update(0, 0, [1, 2], ["car"], ["R1"])
