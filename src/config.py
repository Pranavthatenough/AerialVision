"""Configuration loading with defaults and validation."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULTS: Dict[str, Any] = {
    "model": {"weights": "yolov8n.pt", "device": "auto", "conf": 0.25, "iou": 0.5,
              "imgsz": 960, "half": False},
    "classes": {"include": ["car", "van", "truck", "bus", "motorcycle", "tricycle"]},
    "tracking": {"track_high_thresh": 0.25, "track_low_thresh": 0.1, "new_track_thresh": 0.25,
                 "track_buffer": 30, "match_thresh": 0.8, "fuse_score": True, "min_track_frames": 3},
    "video": {"frame_skip": 1, "max_frames": None, "trail_length": 30, "write_video": True,
              "h264": True},
    "regions": {"mode": "grid", "grid": {"rows": 2, "cols": 2}, "polygons": []},
    "counting": {"entry_debounce_frames": 3},
    "geo": {"mode": "image", "gcp_file": None},
    "output": {"dir": "outputs"},
}


def deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: Optional[str | Path] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    if path is None and (PROJECT_ROOT / "config.yaml").exists():
        path = PROJECT_ROOT / "config.yaml"
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"config file not found: {p}")
        cfg = deep_merge(cfg, yaml.safe_load(p.read_text()) or {})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    m = cfg["model"]
    for k in ("conf", "iou"):
        if not 0 <= float(m[k]) <= 1:
            raise ValueError(f"model.{k} must be within [0, 1]")
    if int(m["imgsz"]) < 32 or int(m["imgsz"]) % 32:
        raise ValueError("model.imgsz must be a positive multiple of 32")
    if int(cfg["video"]["frame_skip"]) < 1:
        raise ValueError("video.frame_skip must be >= 1")
    if cfg["geo"]["mode"] not in ("image", "georeferenced"):
        raise ValueError("geo.mode must be 'image' or 'georeferenced'")
    if cfg["geo"]["mode"] == "georeferenced" and not cfg["geo"].get("gcp_file"):
        raise ValueError("geo.mode 'georeferenced' requires geo.gcp_file")
