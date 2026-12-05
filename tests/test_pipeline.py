"""End-to-end pipeline on synthetic video with known ground truth, plus bad-input handling."""
import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest

from src.geojson.exporter import validate_geojson
from src.pipeline import EmptyVideoError, FrameSource, Pipeline

from .conftest import make_video

pytest.importorskip("ultralytics")


def test_end_to_end_known_counts(tmp_path, cfg, fake_detector):
    # car drives left->right across the top (R1 -> R2); truck stays bottom-left (R3);
    # bus appears mid-video in bottom-right (R4).
    video = make_video(tmp_path / "synthetic.mp4", [
        {"color": (255, 0, 0), "start": (20, 60), "vel": (9, 0), "wh": (40, 22)},
        {"color": (0, 0, 255), "start": (60, 230), "vel": (1, 0), "wh": (50, 26)},
        {"color": (0, 255, 0), "start": (400, 220), "vel": (2, 1), "wh": (60, 30), "frames": (25, 60)},
    ], n_frames=60)
    res = Pipeline(cfg, detector=fake_detector).run(video, tmp_path / "out", "synthetic")
    s = res.summary
    assert s["unique_vehicles"] == 3
    assert s["class_counts"] == {"car": 1, "van": 0, "truck": 1, "bus": 1, "motorcycle": 0, "tricycle": 0}
    r = s["regions"]
    assert r["R1"]["unique_vehicle_count"] == 1 and r["R2"]["unique_vehicle_count"] == 1  # car crossed
    assert r["R3"]["truck_count"] == 1 and r["R4"]["bus_count"] == 1
    assert r["R2"]["region_entry_count"] == 1
    assert res.frames_read == res.frames_processed == 60

    for k in ("video", "tracks_csv", "mot_txt", "entries_csv", "regions_csv", "summary_json", "geojson"):
        assert res.paths[k] and os.path.exists(res.paths[k]), k
    tracks = pd.read_csv(res.paths["tracks_csv"])
    assert tracks["track_id"].nunique() == 3
    assert validate_geojson(res.paths["geojson"])["n_features"] == 4
    meta = json.loads(open(res.paths["summary_json"]).read())
    assert meta["frames_processed"] == 60
    cap = cv2.VideoCapture(res.paths["video"])
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 60


def test_frame_skip(tmp_path, cfg, fake_detector):
    video = make_video(tmp_path / "v.mp4", [{"color": (255, 0, 0), "start": (20, 60), "vel": (4, 0), "wh": (40, 22)}], 40)
    cfg["video"]["frame_skip"] = 2
    res = Pipeline(cfg, detector=fake_detector).run(video, tmp_path / "out")
    assert res.frames_read == 40 and res.frames_processed == 20
    assert res.summary["unique_vehicles"] == 1


def test_video_with_no_vehicles(tmp_path, cfg, fake_detector):
    video = make_video(tmp_path / "empty_scene.mp4", [], 10)
    res = Pipeline(cfg, detector=fake_detector).run(video, tmp_path / "out")
    assert res.summary["unique_vehicles"] == 0
    assert validate_geojson(res.paths["geojson"])["n_features"] == 4


def test_image_sequence_source(tmp_path, cfg, fake_detector):
    seq = tmp_path / "seq"
    seq.mkdir()
    for f in range(15):
        img = np.full((200, 300, 3), 90, np.uint8)
        cv2.rectangle(img, (10 + 5 * f, 40), (40 + 5 * f, 60), (255, 0, 0), -1)
        cv2.imwrite(str(seq / f"{f + 1:07d}.jpg"), img)
    res = Pipeline(cfg, detector=fake_detector).run(seq, tmp_path / "out")
    assert res.summary["unique_vehicles"] == 1
    mot = pd.read_csv(res.paths["mot_txt"], header=None)
    assert mot[0].min() == 1  # MOT frames are 1-indexed


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        FrameSource("does/not/exist.mp4")


def test_unsupported_extension(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("hi")
    with pytest.raises(ValueError):
        FrameSource(p)


def test_corrupt_video(tmp_path, cfg, fake_detector):
    p = tmp_path / "broken.mp4"
    p.write_bytes(b"\x00not a video" * 100)
    with pytest.raises((EmptyVideoError, ValueError)):
        Pipeline(cfg, detector=fake_detector).run(p, tmp_path / "out")


def test_zero_byte_video(tmp_path, cfg, fake_detector):
    p = tmp_path / "zero.mp4"
    p.write_bytes(b"")
    with pytest.raises((EmptyVideoError, ValueError)):
        Pipeline(cfg, detector=fake_detector).run(p, tmp_path / "out")


def test_empty_image_folder(tmp_path):
    (tmp_path / "frames").mkdir()
    with pytest.raises(EmptyVideoError):
        FrameSource(tmp_path / "frames")


def test_invalid_config_values():
    from src.config import load_config

    for bad in ({"model": {"conf": 2}}, {"model": {"imgsz": 100}}, {"video": {"frame_skip": 0}},
                {"geo": {"mode": "georeferenced", "gcp_file": None}}):
        with pytest.raises(ValueError):
            load_config(None, bad)
