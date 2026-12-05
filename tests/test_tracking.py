"""Tracking: ID persistence, occlusion, new objects, trajectories."""
import csv

import numpy as np
import pytest

from src.detection.detector import Detections
from src.tracking.tracker import VehicleTracker
from src.tracking.trajectory import HISTORY_COLUMNS, TrajectoryStore, bottom_center

pytest.importorskip("ultralytics")


def dets(boxes, cats=None, conf=0.9):
    boxes = np.array(boxes, np.float32).reshape(-1, 4)
    cats = cats or ["car"] * len(boxes)
    return Detections(boxes, np.full(len(boxes), conf), np.zeros(len(boxes)), cats)


def box(x, y, w=40, h=20):
    return [x, y, x + w, y + h]


def test_ids_persist_for_two_moving_vehicles():
    tr = VehicleTracker(frame_rate=30)
    seen = {"a": set(), "b": set()}
    for f in range(30):
        t = tr.update(dets([box(10 + 4 * f, 50), box(500 - 3 * f, 300)], ["car", "truck"]))
        for b, tid, cat in zip(t.xyxy, t.track_id, t.category):
            seen["a" if b[1] < 150 else "b"].add((int(tid), cat))
    assert len(seen["a"]) == 1 and len(seen["b"]) == 1
    assert seen["a"] != seen["b"]
    assert next(iter(seen["b"]))[1] == "truck"


def test_id_survives_short_occlusion():
    tr = VehicleTracker(frame_rate=30, track_buffer=30)
    ids = []
    for f in range(40):
        visible = not (15 <= f < 22)  # 7-frame occlusion
        t = tr.update(dets([box(20 + 5 * f, 100)]) if visible else dets([]))
        ids.extend(int(i) for i in t.track_id)
    assert len(set(ids)) == 1


def test_new_vehicle_gets_new_id():
    tr = VehicleTracker(frame_rate=30)
    ids = set()
    for f in range(20):
        b = [box(20 + 5 * f, 100)] + ([box(600, 300 - 2 * f)] if f >= 10 else [])
        ids |= {int(i) for i in tr.update(dets(b)).track_id}
    assert len(ids) == 2


def test_empty_input():
    tr = VehicleTracker()
    t = tr.update(dets([]))
    assert len(t) == 0


def test_bottom_center():
    bc = bottom_center(np.array([[10, 20, 30, 60]]))
    assert bc.tolist() == [[20.0, 60.0]]


def test_trajectory_store_and_csv(tmp_path):
    tr = VehicleTracker()
    p = tmp_path / "tracks.csv"
    store = TrajectoryStore(trail_length=5, csv_path=p)
    for f in range(12):
        cats = ["van"] if f % 4 else ["car"]  # class flicker: van wins the vote
        t = tr.update(dets([box(10 + 6 * f, 40)], cats))
        store.update(f, f / 30, t, ["R1"] * len(t))
    store.close()
    assert len(store.summaries) == 1
    s = next(iter(store.summaries.values()))
    assert s.category == "van"
    assert len(next(iter(store.trails.values()))) == 5  # bounded trail
    rows = list(csv.DictReader(open(p)))
    assert list(rows[0].keys()) == HISTORY_COLUMNS
    assert len(rows) == store.n_records > 0
    r = rows[-1]
    assert float(r["bottom_y"]) == pytest.approx(float(r["y2"]))
