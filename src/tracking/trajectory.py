"""Per-track history and trajectories.

Keeps:
* a short rolling trail of bottom-center points per track (for drawing),
* a per-track summary (first/last frame, frames seen, class votes),
* the full tracking history, streamed to CSV row by row so long videos never
  hold every record in memory.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .tracker import Tracks

HISTORY_COLUMNS = [
    "frame", "timestamp_s", "track_id", "category", "confidence",
    "x1", "y1", "x2", "y2", "center_x", "center_y", "bottom_x", "bottom_y", "region_id",
]


def bottom_center(xyxy: np.ndarray) -> np.ndarray:
    """(x, y) of the bottom-center of each box. For nadir/oblique drone views this
    is the best proxy for where the vehicle touches the ground."""
    xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
    return np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], axis=1)


def box_center(xyxy: np.ndarray) -> np.ndarray:
    xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
    return np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2], axis=1)


@dataclass
class TrackSummary:
    track_id: int
    first_frame: int
    last_frame: int
    frames_seen: int = 0
    class_votes: Counter = field(default_factory=Counter)
    conf_sum: float = 0.0

    @property
    def category(self) -> str:
        """Majority vote over the track's life (smooths per-frame class flicker)."""
        return self.class_votes.most_common(1)[0][0] if self.class_votes else "unknown"

    @property
    def mean_conf(self) -> float:
        return self.conf_sum / max(1, self.frames_seen)


class TrajectoryStore:
    def __init__(self, trail_length: int = 30, csv_path: Optional[str | Path] = None) -> None:
        self.trail_length = int(trail_length)
        self.trails: Dict[int, Deque[Tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=self.trail_length)
        )
        self.summaries: Dict[int, TrackSummary] = {}
        self.n_records = 0
        self._fh = None
        self._writer = None
        if csv_path is not None:
            Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(csv_path, "w", newline="")
            self._writer = csv.writer(self._fh)
            self._writer.writerow(HISTORY_COLUMNS)

    def update(
        self, frame_idx: int, timestamp: float, tracks: Tracks,
        region_ids: Optional[List[Optional[str]]] = None,
    ) -> None:
        if len(tracks) == 0:
            return
        bc = bottom_center(tracks.xyxy)
        cc = box_center(tracks.xyxy)
        for i, tid in enumerate(tracks.track_id):
            tid = int(tid)
            cat = tracks.category[i]
            conf = float(tracks.conf[i])
            s = self.summaries.get(tid)
            if s is None:
                s = self.summaries[tid] = TrackSummary(tid, frame_idx, frame_idx)
            s.last_frame = frame_idx
            s.frames_seen += 1
            s.class_votes[cat] += 1
            s.conf_sum += conf
            self.trails[tid].append((int(bc[i, 0]), int(bc[i, 1])))
            self.n_records += 1
            if self._writer is not None:
                x1, y1, x2, y2 = (float(v) for v in tracks.xyxy[i])
                rid = region_ids[i] if region_ids is not None else None
                self._writer.writerow([
                    frame_idx, round(timestamp, 3), tid, cat, round(conf, 4),
                    round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                    round(float(cc[i, 0]), 1), round(float(cc[i, 1]), 1),
                    round(float(bc[i, 0]), 1), round(float(bc[i, 1]), 1), rid or "",
                ])

    def active_trails(self, track_ids) -> Dict[int, List[Tuple[int, int]]]:
        return {int(t): list(self.trails[int(t)]) for t in track_ids if int(t) in self.trails}

    def confirmed_ids(self, min_frames: int = 1) -> List[int]:
        return [t for t, s in self.summaries.items() if s.frames_seen >= min_frames]

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._writer = None
