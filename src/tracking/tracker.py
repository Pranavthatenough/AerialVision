"""ByteTrack multi-object tracking.

We reuse Ultralytics' ByteTrack implementation (``ultralytics.trackers.BYTETracker``)
but feed it our own :class:`Detections`, so detection and tracking stay separate,
independently testable stages instead of one opaque ``model.track()`` call.

How ByteTrack works, briefly:
1. A Kalman filter predicts where every existing track should be this frame.
2. High-confidence detections are matched to predictions by IoU (Hungarian).
3. *Low*-confidence detections get a second chance to match the leftover tracks.
   This is ByteTrack's key idea: a partly occluded car often scores low, and
   discarding it would break its ID.
4. Unmatched tracks are kept "lost" for ``track_buffer`` frames (occlusion
   handling) before being removed; unmatched confident detections start new tracks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np

from src.detection.detector import Detections


@dataclass
class Tracks:
    """Confirmed tracks for one frame. All arrays share length N."""

    xyxy: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    track_id: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int64))
    conf: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    category: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.track_id)


class _DetBatch:
    """Minimal stand-in for Ultralytics ``Boxes`` as consumed by BYTETracker.update()."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, np.float32).reshape(-1)
        self.cls = np.asarray(cls, np.float32).reshape(-1)

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx: Any) -> "_DetBatch":
        return _DetBatch(self.xyxy[idx], self.conf[idx], self.cls[idx])


DEFAULT_TRACKER_ARGS: Dict[str, Any] = {
    "track_high_thresh": 0.25,   # stage-1 association threshold
    "track_low_thresh": 0.1,     # stage-2 (low score) association threshold
    "new_track_thresh": 0.25,    # min score to start a new track
    "track_buffer": 30,          # frames (at 30 fps) a lost track is kept alive (occlusion)
    "match_thresh": 0.8,         # IoU-cost threshold for matching
    "fuse_score": True,          # fuse detection score into the IoU cost
}


class VehicleTracker:
    """Stateful ByteTrack wrapper. Create one per video."""

    def __init__(self, frame_rate: float = 30.0, **kwargs: Any) -> None:
        args = dict(DEFAULT_TRACKER_ARGS)
        args.update({k: v for k, v in kwargs.items() if k in DEFAULT_TRACKER_ARGS})
        args["tracker_type"] = "bytetrack"
        self.frame_rate = max(1.0, float(frame_rate))
        # `track_buffer` is defined at 30 fps (ByteTrack convention). Convert it to
        # frames of the stream actually being tracked, so that frame skipping keeps the
        # same occlusion window in *seconds*.
        args["track_buffer_30fps"] = args["track_buffer"]
        args["track_buffer"] = max(1, int(round(args["track_buffer"] * self.frame_rate / 30.0)))
        self.args = SimpleNamespace(**args)
        self._tracker = self._make()

    def _make(self) -> Any:
        from ultralytics.trackers.byte_tracker import BYTETracker

        # Older Ultralytics versions take frame_rate and rescale the buffer themselves;
        # passing 30 makes that rescaling a no-op, since we already did it above.
        try:
            return BYTETracker(self.args, frame_rate=30)
        except TypeError:
            return BYTETracker(self.args)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], frame_rate: float = 30.0) -> "VehicleTracker":
        return cls(frame_rate=frame_rate, **cfg.get("tracking", {}))

    def reset(self) -> None:
        self._tracker = self._make()

    def update(self, dets: Detections, frame: np.ndarray | None = None) -> Tracks:
        batch = _DetBatch(dets.xyxy, dets.conf, dets.class_id)
        out = self._tracker.update(batch, frame)
        if out is None or len(out) == 0:
            return Tracks()
        out = np.asarray(out)
        # Ultralytics output columns: x1, y1, x2, y2, track_id, score, cls, det_index
        det_idx = out[:, -1].astype(int)
        return Tracks(
            xyxy=out[:, :4].astype(np.float32),
            track_id=out[:, 4].astype(np.int64),
            conf=out[:, 5].astype(np.float32),
            category=[dets.category[i] for i in det_idx],
        )
