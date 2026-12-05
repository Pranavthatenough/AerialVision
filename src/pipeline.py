"""End-to-end AerialVision pipeline.

video/image-sequence -> frames -> YOLOv8 -> ByteTrack -> bottom-center anchors
-> region assignment -> counting -> annotated video + CSV + GeoJSON + summary.

Frames are streamed one at a time (never all loaded into memory). Each stage is
an injected object, so tests can swap the YOLO detector for a fake one.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from src.detection.detector import Detections, VehicleDetector
from src.geojson.exporter import build_feature_collection, save_geojson, validate_geojson
from src.spatial.georeferencing import Georeferencer
from src.spatial.region_manager import RegionManager
from src.spatial.vehicle_counter import VehicleCounter
from src.tracking.tracker import VehicleTracker
from src.tracking.trajectory import TrajectoryStore, bottom_center
from src.visualization.annotator import FrameAnnotator

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv"}


class EmptyVideoError(ValueError):
    """Raised when a source yields no decodable frames."""


# --------------------------------------------------------------------- sources
class FrameSource:
    """Iterates frames from a video file OR a folder of images (VisDrone-MOT sequences)."""

    def __init__(self, source: str | Path, fps_if_images: float = 30.0) -> None:
        self.path = Path(source)
        if not self.path.exists():
            raise FileNotFoundError(f"input not found: {self.path}")
        self.is_images = self.path.is_dir()
        if self.is_images:
            self.files = sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            if not self.files:
                raise EmptyVideoError(f"no images found in {self.path}")
            first = cv2.imread(str(self.files[0]))
            if first is None:
                raise EmptyVideoError(f"cannot read image {self.files[0]}")
            self.height, self.width = first.shape[:2]
            self.fps = float(fps_if_images)
            self.n_frames = len(self.files)
        else:
            if self.path.suffix.lower() not in VIDEO_EXTS:
                raise ValueError(f"unsupported file type '{self.path.suffix}'. Use one of {sorted(VIDEO_EXTS)}")
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                raise ValueError(f"OpenCV could not open video {self.path}")
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            self.fps = float(fps) if fps and fps > 0 and not np.isnan(fps) else 30.0
            self.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            if self.width <= 0 or self.height <= 0:
                raise EmptyVideoError(f"video {self.path} has no decodable frames")

    def frames(self) -> Iterator[Tuple[int, np.ndarray]]:
        if self.is_images:
            for i, f in enumerate(self.files):
                img = cv2.imread(str(f))
                if img is not None:
                    yield i, img
            return
        cap = cv2.VideoCapture(str(self.path))
        try:
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield i, frame
                i += 1
        finally:
            cap.release()


# --------------------------------------------------------------------- results
@dataclass
class PipelineResult:
    video_id: str
    summary: Dict[str, Any]
    paths: Dict[str, str]
    frames_read: int
    frames_processed: int
    processing_time_s: float
    processing_fps: float
    width: int
    height: int
    source_fps: float
    device: str
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


# -------------------------------------------------------------------- pipeline
class Pipeline:
    def __init__(self, cfg: Dict[str, Any], detector: Any = None,
                 tracker_factory: Optional[Callable[[float], Any]] = None) -> None:
        self.cfg = cfg
        self.detector = detector if detector is not None else VehicleDetector.from_config(cfg)
        self.tracker_factory = tracker_factory or (lambda fps: VehicleTracker.from_config(cfg, fps))

    def run(self, source: str | Path, output_dir: Optional[str | Path] = None,
            video_id: Optional[str] = None,
            progress: Optional[Callable[[int, int, float], None]] = None) -> PipelineResult:
        cfg = self.cfg
        src = FrameSource(source)
        video_id = video_id or src.path.stem
        out = Path(output_dir or cfg["output"]["dir"])
        paths = {
            "video": str(out / "videos" / f"{video_id}_annotated.mp4"),
            "tracks_csv": str(out / "tracking" / f"{video_id}_tracks.csv"),
            "mot_txt": str(out / "tracking" / f"{video_id}_mot.txt"),
            "entries_csv": str(out / "reports" / f"{video_id}_entry_events.csv"),
            "regions_csv": str(out / "reports" / f"{video_id}_region_stats.csv"),
            "summary_json": str(out / "reports" / f"{video_id}_summary.json"),
            "geojson": str(out / "geojson" / f"{video_id}_regions.geojson"),
        }
        for p in paths.values():
            Path(p).parent.mkdir(parents=True, exist_ok=True)

        vcfg = cfg["video"]
        skip = int(vcfg.get("frame_skip", 1))
        max_frames = vcfg.get("max_frames")
        eff_fps = src.fps / skip

        regions = RegionManager.from_config(cfg, src.width, src.height)
        georef = None
        warnings: List[str] = []
        if cfg["geo"]["mode"] == "georeferenced":
            georef = Georeferencer.from_file(cfg["geo"]["gcp_file"])
            if georef.warning:
                warnings.append(georef.warning)
        tracker = self.tracker_factory(eff_fps)
        counter = VehicleCounter.from_config(cfg, regions.ids)
        store = TrajectoryStore(vcfg.get("trail_length", 30), paths["tracks_csv"])
        annot = FrameAnnotator(regions)

        writer = None
        raw_video = Path(paths["video"]).with_suffix(".raw.mp4")
        if vcfg.get("write_video", True):
            writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                     max(eff_fps, 1.0), (src.width, src.height))
            if not writer.isOpened():
                warnings.append("OpenCV VideoWriter failed to open; annotated video skipped")
                writer = None

        mot_fh = open(paths["mot_txt"], "w")
        frames_read = processed = 0
        total_est = src.n_frames if not max_frames else min(src.n_frames or max_frames, max_frames)
        t0 = time.perf_counter()
        try:
            for idx, frame in src.frames():
                if max_frames and idx >= max_frames:
                    break
                frames_read += 1
                if idx % skip:
                    continue
                ts = idx / src.fps
                dets: Detections = self.detector.detect(frame)
                tracks = tracker.update(dets, frame)
                anchors = bottom_center(tracks.xyxy)
                rids = regions.assign_points(anchors)
                counter.update(idx, ts, tracks.track_id.tolist(), tracks.category, rids)
                store.update(idx, ts, tracks, rids)
                for b, tid, c in zip(tracks.xyxy, tracks.track_id, tracks.conf):
                    mot_fh.write(f"{idx + 1},{int(tid)},{b[0]:.2f},{b[1]:.2f},{b[2]-b[0]:.2f},"
                                 f"{b[3]-b[1]:.2f},{c:.4f},-1,-1,-1\n")
                processed += 1
                if writer is not None:
                    live = counter.live_counts()
                    elapsed = time.perf_counter() - t0
                    annot.draw_regions(frame, live)
                    annot.draw_tracks(frame, tracks.xyxy, tracks.track_id, tracks.category,
                                      tracks.conf, store.active_trails(tracks.track_id))
                    annot.draw_panel(frame, [
                        f"Unique vehicles: {live['unique_total']}",
                        f"In view now: {len(tracks)}",
                        f"Frame {idx + 1}/{src.n_frames or '?'}",
                        f"Proc FPS: {processed / max(elapsed, 1e-6):.1f}",
                    ])
                    writer.write(frame)
                if progress is not None:
                    progress(idx + 1, total_est, processed / max(time.perf_counter() - t0, 1e-6))
        finally:
            mot_fh.close()
            store.close()
            if writer is not None:
                writer.release()
        elapsed = time.perf_counter() - t0

        if frames_read == 0:
            raise EmptyVideoError(f"no frames could be decoded from {src.path}")

        if writer is not None:
            if not _finalize_video(raw_video, Path(paths["video"]), vcfg.get("h264", True)):
                warnings.append("ffmpeg not found; video saved as MPEG-4 Part 2 (may not play in browsers)")
        else:
            paths["video"] = ""

        summary = counter.summary()
        pd.DataFrame(counter.entry_events(),
                     columns=["track_id", "region_id", "from_region", "frame", "timestamp_s"]
                     ).to_csv(paths["entries_csv"], index=False)
        rows = []
        for reg in regions.regions:
            s = {k: v for k, v in summary["regions"][reg.region_id].items() if k != "track_ids"}
            rows.append({"region_id": reg.region_id, "region_name": reg.name,
                         "area_fraction": round(reg.polygon_norm.area, 4), **s})
        pd.DataFrame(rows).to_csv(paths["regions_csv"], index=False)

        fc = build_feature_collection(regions, summary, video_id, cfg["geo"]["mode"], georef)
        save_geojson(fc, paths["geojson"])
        validation = validate_geojson(paths["geojson"])

        result = PipelineResult(
            video_id=video_id, summary=summary, paths=paths, frames_read=frames_read,
            frames_processed=processed, processing_time_s=round(elapsed, 2),
            processing_fps=round(processed / max(elapsed, 1e-6), 2), width=src.width,
            height=src.height, source_fps=round(src.fps, 3),
            device=getattr(self.detector, "device", "n/a"), warnings=warnings,
        )
        meta = result.to_dict()
        meta.update({
            "processed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": str(src.path), "geojson_validation": validation,
            "regions": [{"region_id": r.region_id, "region_name": r.name,
                         "polygon_norm": [list(map(float, c)) for c in r.polygon_norm.exterior.coords]}
                        for r in regions.regions],
            "config": cfg,
        })
        Path(paths["summary_json"]).write_text(json.dumps(meta, indent=2, default=str))
        return result


def _finalize_video(raw: Path, final: Path, h264: bool) -> bool:
    """Re-encode to H.264/yuv420p so browsers (and Streamlit) can play it."""
    ff = shutil.which("ffmpeg")
    if h264 and ff:
        cmd = [ff, "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-preset",
               "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final)]
        if subprocess.run(cmd).returncode == 0:
            raw.unlink(missing_ok=True)
            return True
    shutil.move(str(raw), str(final))
    return not h264
