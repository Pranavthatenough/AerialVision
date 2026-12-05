"""Detection: class mapping, filtering, input validation, and (if weights exist) real YOLO."""
from pathlib import Path

import numpy as np
import pytest

from src.detection.class_mapping import (
    VEHICLE_CATEGORIES, VISDRONE_RAW_TO_TRAIN_ID, build_model_class_map, name_to_category,
    visdrone_raw_to_category,
)
from src.detection.detector import Detections, VehicleDetector

COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus",
              6: "train", 7: "truck", 8: "boat"}
VISDRONE_YOLO_NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
                       "awning-tricycle", "bus", "motor"]


class TestClassMapping:
    def test_coco_map_uses_names_not_ids(self):
        m = build_model_class_map(COCO_NAMES)
        assert m == {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    def test_visdrone_yolo_map(self):
        m = build_model_class_map(VISDRONE_YOLO_NAMES)
        assert m == {3: "car", 4: "van", 5: "truck", 6: "tricycle", 7: "tricycle", 8: "bus", 9: "motorcycle"}

    @pytest.mark.parametrize("raw,expected", [
        (0, None), (1, None), (2, None), (3, None),  # ignored, pedestrian, people, bicycle
        (4, "car"), (5, "van"), (6, "truck"), (7, "tricycle"), (8, "tricycle"),
        (9, "bus"), (10, "motorcycle"), (11, None),
    ])
    def test_visdrone_raw(self, raw, expected):
        assert visdrone_raw_to_category(raw) == expected

    def test_non_motor_never_vehicle(self):
        for n in ("pedestrian", "people", "person", "bicycle", "Bicycle "):
            assert name_to_category(n) is None

    def test_train_ids_cover_only_vehicles(self):
        assert set(VISDRONE_RAW_TO_TRAIN_ID) == {4, 5, 6, 7, 8, 9, 10}
        assert set(VISDRONE_RAW_TO_TRAIN_ID.values()) == set(range(len(VEHICLE_CATEGORIES)))

    def test_include_filter(self):
        assert build_model_class_map(COCO_NAMES, include=["car", "bus"]) == {2: "car", 5: "bus"}

    def test_unknown_include_rejected(self):
        with pytest.raises(ValueError):
            build_model_class_map(COCO_NAMES, include=["car", "spaceship"])


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = np.array(xyxy, float), np.array(conf, float), np.array(cls, float)

    def __len__(self):
        return len(self.conf)


class _FakeModel:
    names = COCO_NAMES


class TestDetector:
    def test_parse_filters_non_vehicles(self):
        d = VehicleDetector(model=_FakeModel())
        boxes = _FakeBoxes([[0, 0, 10, 10], [5, 5, 20, 20], [1, 1, 3, 3]], [0.9, 0.8, 0.7], [2, 0, 7])
        out = d.parse_boxes(boxes)
        assert len(out) == 2
        assert out.category == ["car", "truck"]
        assert out.xyxy.shape == (2, 4)

    def test_parse_empty(self):
        d = VehicleDetector(model=_FakeModel())
        assert len(d.parse_boxes(_FakeBoxes(np.zeros((0, 4)), [], []))) == 0
        assert len(d.parse_boxes(None)) == 0

    def test_invalid_frame_rejected(self):
        d = VehicleDetector(model=_FakeModel())
        for bad in (None, np.zeros((10, 10)), "frame.jpg"):
            with pytest.raises(ValueError):
                d.detect(bad)

    def test_bad_thresholds(self):
        with pytest.raises(ValueError):
            VehicleDetector(model=_FakeModel(), conf=1.5)

    def test_model_without_vehicles_rejected(self):
        class M:
            names = {0: "cat", 1: "dog"}
        with pytest.raises(ValueError):
            VehicleDetector(model=M())

    def test_detections_length_check(self):
        with pytest.raises(ValueError):
            Detections(np.zeros((2, 4)), np.zeros(2), np.zeros(2), ["car"])


def _weights_available() -> bool:
    return Path("yolov8n.pt").exists() or Path("models/yolov8n.pt").exists()


@pytest.mark.skipif(not _weights_available(), reason="yolov8n.pt not downloaded")
def test_real_yolo_on_sample_image():
    """Real model on Ultralytics' bundled bus.jpg: must find the bus, never a person."""
    import cv2
    import ultralytics

    w = "yolov8n.pt" if Path("yolov8n.pt").exists() else "models/yolov8n.pt"
    img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    d = VehicleDetector(weights=w, conf=0.25, imgsz=640, device="cpu")
    out = d.detect(img)
    assert "bus" in out.category
    assert all(c in VEHICLE_CATEGORIES for c in out.category)
    assert (out.conf >= 0.25).all()
    assert (out.xyxy[:, 2] > out.xyxy[:, 0]).all() and (out.xyxy[:, 3] > out.xyxy[:, 1]).all()
