"""Vehicle counting: unique vehicles and region entries.

Two metrics, deliberately kept separate:

MODE 1 - UNIQUE VEHICLES
    Each tracking ID counts once. Globally, a car seen in 100 frames is 1 car.
    Per region, a car counts once in every region it has *ever* been in, so a
    car that drives from R1 to R2 adds 1 to R1 and 1 to R2. Therefore the sum of
    per-region unique counts can exceed the global unique count; that is expected.

MODE 2 - REGION ENTRY COUNT
    Every time a vehicle's (debounced) region changes INTO a region, that region
    gets one entry event. Leaving and coming back = 2 entries. The first region a
    vehicle is confirmed in also counts as an entry (it entered the monitored
    view there).

Safeguards against double counting / jitter:
* Counting is keyed on tracking ID, never on detections.
* ``entry_debounce_frames``: a vehicle must stay in a new region for N
  consecutive processed frames before the change is accepted. This stops a car
  whose bottom-center jitters across a boundary from producing dozens of entries.
* ``min_track_frames``: tracks shorter than this are treated as noise (false
  positives / fragments) and excluded from every reported count.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from src.detection.class_mapping import VEHICLE_CATEGORIES


@dataclass
class _TrackState:
    confirmed_region: Optional[str] = None
    candidate_region: Optional[str] = None
    candidate_frames: int = 0
    has_confirmed: bool = False
    frames_seen: int = 0
    class_votes: Counter = field(default_factory=Counter)
    regions_visited: set = field(default_factory=set)


@dataclass
class EntryEvent:
    track_id: int
    region_id: str
    from_region: Optional[str]
    frame: int
    timestamp_s: float


class VehicleCounter:
    def __init__(
        self, region_ids: Sequence[str], entry_debounce_frames: int = 3, min_track_frames: int = 3,
    ) -> None:
        if entry_debounce_frames < 1 or min_track_frames < 1:
            raise ValueError("entry_debounce_frames and min_track_frames must be >= 1")
        self.region_ids = list(region_ids)
        self.debounce = int(entry_debounce_frames)
        self.min_track_frames = int(min_track_frames)
        self.tracks: Dict[int, _TrackState] = defaultdict(_TrackState)
        self.events: List[EntryEvent] = []
        self.observations: Counter = Counter()  # region_id -> track-frame observations

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], region_ids: Sequence[str]) -> "VehicleCounter":
        c = cfg.get("counting", {}) or {}
        t = cfg.get("tracking", {}) or {}
        return cls(region_ids, c.get("entry_debounce_frames", 3), t.get("min_track_frames", 3))

    # ------------------------------------------------------------------ update
    def update(
        self, frame_idx: int, timestamp: float, track_ids: Sequence[int],
        categories: Sequence[str], region_ids: Sequence[Optional[str]],
    ) -> None:
        if not (len(track_ids) == len(categories) == len(region_ids)):
            raise ValueError("track_ids, categories and region_ids must have equal length")
        for tid, cat, rid in zip(track_ids, categories, region_ids):
            tid = int(tid)
            st = self.tracks[tid]
            st.frames_seen += 1
            st.class_votes[cat] += 1
            if rid is not None:
                self.observations[rid] += 1
            self._debounce(st, tid, rid, frame_idx, timestamp)

    def _debounce(self, st: _TrackState, tid: int, rid: Optional[str], frame: int, ts: float) -> None:
        if st.has_confirmed and rid == st.confirmed_region:
            st.candidate_region, st.candidate_frames = None, 0
            return
        if rid == st.candidate_region:
            st.candidate_frames += 1
        else:
            st.candidate_region, st.candidate_frames = rid, 1
        if st.candidate_frames >= self.debounce:
            prev = st.confirmed_region
            st.confirmed_region, st.has_confirmed = rid, True
            st.candidate_region, st.candidate_frames = None, 0
            if rid is not None:
                st.regions_visited.add(rid)
                self.events.append(EntryEvent(tid, rid, prev, frame, ts))

    # ----------------------------------------------------------------- queries
    def _valid_ids(self) -> set:
        return {t for t, s in self.tracks.items() if s.frames_seen >= self.min_track_frames}

    def track_category(self, tid: int) -> str:
        votes = self.tracks[tid].class_votes
        return votes.most_common(1)[0][0] if votes else "unknown"

    def current_region(self, tid: int) -> Optional[str]:
        st = self.tracks.get(int(tid))
        return st.confirmed_region if st else None

    def live_counts(self) -> Dict[str, Any]:
        """Cheap running totals for the video overlay."""
        valid = self._valid_ids()
        per_region = {r: 0 for r in self.region_ids}
        for t in valid:
            for r in self.tracks[t].regions_visited:
                if r in per_region:
                    per_region[r] += 1
        entries = Counter(e.region_id for e in self.events if e.track_id in valid)
        return {"unique_total": len(valid), "unique_per_region": per_region,
                "entries_per_region": {r: entries.get(r, 0) for r in self.region_ids}}

    def summary(self) -> Dict[str, Any]:
        valid = self._valid_ids()
        cats = {t: self.track_category(t) for t in valid}
        global_classes = Counter(cats.values())
        regions: Dict[str, Dict[str, Any]] = {}
        valid_events = [e for e in self.events if e.track_id in valid]
        for r in self.region_ids:
            ids = sorted(t for t in valid if r in self.tracks[t].regions_visited)
            cls_counts = Counter(cats[t] for t in ids)
            regions[r] = {
                "unique_vehicle_count": len(ids),
                "region_entry_count": sum(1 for e in valid_events if e.region_id == r),
                **{f"{c}_count": int(cls_counts.get(c, 0)) for c in VEHICLE_CATEGORIES},
                "total_detections": int(self.observations.get(r, 0)),
                "track_ids": ids,
            }
        return {
            "unique_vehicles": len(valid),
            "class_counts": {c: int(global_classes.get(c, 0)) for c in VEHICLE_CATEGORIES},
            "tracks_seen_raw": len(self.tracks),
            "tracks_filtered_as_noise": len(self.tracks) - len(valid),
            "total_entry_events": len(valid_events),
            "regions": regions,
        }

    def entry_events(self) -> List[Dict[str, Any]]:
        valid = self._valid_ids()
        return [e.__dict__.copy() for e in self.events if e.track_id in valid]
