"""YOLOv8 vehicle detector.

Wraps an Ultralytics YOLO model and returns only vehicle detections, already
mapped to AerialVision categories. The output type (:class:`Detections`) is a
plain container of NumPy arrays so the tracker and tests never depend on
Ultralytics internals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .class_mapping import VEHICLE_CATEGORIES, build_model_class_map


@dataclass
class Detections:
    """Detections for one frame. All arrays share length N."""

    xyxy: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    conf: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    class_id: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int32))
    category: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.xyxy = np.asarray(self.xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(self.conf, dtype=np.float32).reshape(-1)
        self.class_id = np.asarray(self.class_id, dtype=np.int32).reshape(-1)
        n = len(self.xyxy)
        if not (len(self.conf) == len(self.class_id) == len(self.category) == n):
            raise ValueError("Detections arrays must all have the same length")

    def __len__(self) -> int:
        return len(self.xyxy)

    def to_records(self) -> List[Dict[str, Any]]:
        return [
            {
                "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3]),
                "confidence": float(c), "class_id": int(k), "category": cat,
            }
            for b, c, k, cat in zip(self.xyxy, self.conf, self.class_id, self.category)
        ]


def resolve_device(device: str = "auto") -> str:
    """Pick 'cuda:0' / 'mps' / 'cpu'. Falls back to CPU if torch is missing a backend."""
    if device and device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # pragma: no cover - torch import failure
        pass
    return "cpu"


class VehicleDetector:
    """YOLOv8 detector restricted to vehicle classes."""

    def __init__(
        self,
        weights: str | Path = "yolov8n.pt",
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 960,
        device: str = "auto",
        include: Optional[List[str]] = None,
        half: bool = False,
        model: Any = None,
    ) -> None:
        if not 0.0 <= conf <= 1.0 or not 0.0 <= iou <= 1.0:
            raise ValueError("conf and iou must be in [0, 1]")
        self.conf, self.iou, self.imgsz = float(conf), float(iou), int(imgsz)
        self.device = resolve_device(device)
        self.half = bool(half) and self.device.startswith("cuda")
        if model is None:
            from ultralytics import YOLO

            from ..config import PROJECT_ROOT

            p = Path(weights)
            if not p.is_absolute() and not p.exists() and (PROJECT_ROOT / p).exists():
                p = PROJECT_ROOT / p  # config paths are relative to the project root, not the CWD
            model = YOLO(str(p))
        self.model = model
        self.names: Dict[int, str] = dict(getattr(model, "names", {}) or {})
        self.class_map = build_model_class_map(self.names, include or VEHICLE_CATEGORIES)
        if not self.class_map:
            raise ValueError(
                "The loaded model has no vehicle classes. Model classes: "
                f"{list(self.names.values())[:20]}"
            )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], **overrides: Any) -> "VehicleDetector":
        m = dict(cfg.get("model", {}))
        m.update({k: v for k, v in overrides.items() if v is not None})
        return cls(
            weights=m.get("weights", "yolov8n.pt"),
            conf=m.get("conf", 0.25),
            iou=m.get("iou", 0.5),
            imgsz=m.get("imgsz", 960),
            device=m.get("device", "auto"),
            half=m.get("half", False),
            include=cfg.get("classes", {}).get("include"),
        )

    def detect(self, frame: np.ndarray) -> Detections:
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
            raise ValueError("frame must be an HxWx3 BGR numpy array")
        results = self.model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            **({"half": True} if self.half else {}),  # 'half' is deprecated in newer Ultralytics; only pass when used
            classes=sorted(self.class_map),  # filter inside NMS: faster + cleaner
            verbose=False,
        )
        return self.parse_boxes(results[0].boxes)

    def parse_boxes(self, boxes: Any) -> Detections:
        """Convert Ultralytics ``Boxes`` (or any object with xyxy/conf/cls) to Detections."""
        if boxes is None or len(boxes) == 0:
            return Detections(category=[])
        xyxy = _np(boxes.xyxy)
        conf = _np(boxes.conf)
        cls = _np(boxes.cls).astype(int)
        keep = np.array([c in self.class_map for c in cls], dtype=bool)
        cls = cls[keep]
        return Detections(
            xyxy=xyxy[keep], conf=conf[keep], class_id=cls,
            category=[self.class_map[int(c)] for c in cls],
        )


def _np(x: Any) -> np.ndarray:
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)
