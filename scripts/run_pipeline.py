"""Run the full pipeline from the command line (same engine as the dashboard).

    python scripts/run_pipeline.py --source data/samples/demo.mp4
    python scripts/run_pipeline.py --source data/raw/VisDrone2019-MOT-val/sequences/uav0000086_00000_v \
        --rows 3 --cols 3 --frame-skip 2
    python scripts/run_pipeline.py --source clip.mp4 --geo-gcp configs/gcp_example.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file or folder of frames")
    ap.add_argument("--config", default=None)
    ap.add_argument("--weights")
    ap.add_argument("--conf", type=float)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--device")
    ap.add_argument("--frame-skip", type=int)
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--rows", type=int)
    ap.add_argument("--cols", type=int)
    ap.add_argument("--regions", help="YAML/JSON file with a 'polygons' list (overrides grid)")
    ap.add_argument("--geo-gcp", help="GCP file -> georeferenced (WGS84) GeoJSON")
    ap.add_argument("--out", default=None)
    ap.add_argument("--video-id", default=None)
    a = ap.parse_args()

    ov: dict = {"model": {}, "video": {}, "regions": {}, "geo": {}}
    for k, key in (("weights", "weights"), ("conf", "conf"), ("imgsz", "imgsz"), ("device", "device")):
        if getattr(a, k) is not None:
            ov["model"][key] = getattr(a, k)
    if a.frame_skip:
        ov["video"]["frame_skip"] = a.frame_skip
    if a.max_frames:
        ov["video"]["max_frames"] = a.max_frames
    if a.rows or a.cols:
        ov["regions"] = {"mode": "grid", "grid": {"rows": a.rows or 2, "cols": a.cols or 2}}
    if a.regions:
        import yaml

        ov["regions"] = {"mode": "polygons", "polygons": yaml.safe_load(Path(a.regions).read_text())["polygons"]}
    if a.geo_gcp:
        ov["geo"] = {"mode": "georeferenced", "gcp_file": a.geo_gcp}
    cfg = load_config(a.config, ov)

    def progress(i: int, n: int, fps: float) -> None:
        if i % 25 == 0 or i == n:
            print(f"\r  frame {i}/{n or '?'}  {fps:.2f} proc-fps", end="", flush=True)

    res = Pipeline(cfg).run(a.source, a.out, a.video_id, progress)
    print()
    s = res.summary
    print(f"Unique vehicles: {s['unique_vehicles']}  {s['class_counts']}")
    print(f"Filtered noise tracks (< min_track_frames): {s['tracks_filtered_as_noise']}")
    for rid, r in s["regions"].items():
        print(f"  {rid}: unique={r['unique_vehicle_count']} entries={r['region_entry_count']}")
    print(f"Processed {res.frames_processed}/{res.frames_read} frames in {res.processing_time_s}s "
          f"({res.processing_fps} fps) on {res.device}")
    for w in res.warnings:
        print("WARNING:", w)
    print(json.dumps(res.paths, indent=2))


if __name__ == "__main__":
    main()
