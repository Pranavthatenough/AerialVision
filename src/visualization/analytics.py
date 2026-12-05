"""Matplotlib analytics charts + a region-map preview image.

All functions return a matplotlib Figure so the dashboard, notebooks and the
report script can reuse them.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.detection.class_mapping import VEHICLE_CATEGORIES  # noqa: E402

CAT_HEX = {"car": "#00bfff", "van": "#ffd700", "truck": "#e74c3c", "bus": "#ff69b4",
           "motorcycle": "#2ecc71", "tricycle": "#5dade2"}
UNIQUE_HEX, ENTRY_HEX = "#2a6fdb", "#f39c12"


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def region_frame(summary: Dict[str, Any], region_names: Dict[str, str]) -> pd.DataFrame:
    rows = []
    for rid, s in summary["regions"].items():
        rows.append({"region_id": rid, "region_name": region_names.get(rid, rid),
                     **{k: v for k, v in s.items() if k != "track_ids"}})
    return pd.DataFrame(rows)


def plot_region_counts(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(df))
    w = 0.38
    b1 = ax.bar(x - w / 2, df["unique_vehicle_count"], w, label="Unique vehicles", color=UNIQUE_HEX)
    b2 = ax.bar(x + w / 2, df["region_entry_count"], w, label="Entry events", color=ENTRY_HEX)
    ax.bar_label(b1, padding=2, fontsize=8)
    ax.bar_label(b2, padding=2, fontsize=8)
    ax.set_xticks(x, [f"{r}\n{n}" for r, n in zip(df["region_id"], df["region_name"])], fontsize=8)
    ax.set_ylabel("Count")
    ax.set_title("Vehicles per region", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_class_distribution(class_counts: Dict[str, int]) -> plt.Figure:
    cats = [c for c in VEHICLE_CATEGORIES if class_counts.get(c, 0) > 0] or list(VEHICLE_CATEGORIES[:4])
    vals = [class_counts.get(c, 0) for c in cats]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.barh(cats, vals, color=[CAT_HEX[c] for c in cats])
    ax.bar_label(bars, padding=3, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Unique vehicles")
    ax.set_title("Vehicle class distribution", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_region_class_stack(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bottom = np.zeros(len(df))
    for c in VEHICLE_CATEGORIES:
        col = f"{c}_count"
        if col in df and df[col].sum() > 0:
            ax.bar(df["region_id"], df[col], bottom=bottom, label=c, color=CAT_HEX[c])
            bottom += df[col].to_numpy()
    ax.set_ylabel("Unique vehicles")
    ax.set_title("Class mix per region", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_density(df: pd.DataFrame) -> plt.Figure:
    """Unique vehicles per 10% of frame area: lets unequal custom polygons be compared."""
    dens = df["unique_vehicle_count"] / (df["area_fraction"] * 10).replace(0, np.nan)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bars = ax.bar(df["region_id"], dens.fillna(0), color="#8e44ad")
    ax.bar_label(bars, labels=[f"{v:.1f}" for v in dens.fillna(0)], padding=2, fontsize=8)
    ax.set_ylabel("Vehicles per 10% of frame")
    ax.set_title("Area-normalised traffic density", loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_entries_over_time(entries: pd.DataFrame, region_ids: List[str], bin_s: float = 5.0) -> Optional[plt.Figure]:
    if entries is None or entries.empty:
        return None
    end = max(entries["timestamp_s"].max(), bin_s)
    bins = np.arange(0, end + bin_s, bin_s)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for rid in region_ids:
        t = entries.loc[entries["region_id"] == rid, "timestamp_s"]
        h, _ = np.histogram(t, bins=bins)
        ax.plot(bins[:-1], h, marker="o", ms=3, lw=1.5, label=rid)
    ax.set_xlabel("Video time (s)")
    ax.set_ylabel(f"Entries per {bin_s:g}s")
    ax.set_title("Region entry events over time", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=4)
    _style(ax)
    fig.tight_layout()
    return fig


def region_preview(frame: np.ndarray, regions: Any, summary: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """RGB image of the first frame with region polygons and counts drawn on it."""
    from src.visualization.annotator import FrameAnnotator

    img = frame.copy()
    live = None
    if summary:
        live = {"unique_per_region": {r: s["unique_vehicle_count"] for r, s in summary["regions"].items()},
                "entries_per_region": {r: s["region_entry_count"] for r, s in summary["regions"].items()}}
    FrameAnnotator(regions, region_alpha=0.18).draw_regions(img, live)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def plot_trajectories(tracks: pd.DataFrame, width: int, height: int, max_tracks: int = 300) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 7 * height / max(width, 1)))
    for i, (tid, g) in enumerate(tracks.groupby("track_id")):
        if i >= max_tracks:
            break
        cat = g["category"].mode().iat[0]
        ax.plot(g["bottom_x"], g["bottom_y"], lw=1, alpha=0.7, color=CAT_HEX.get(cat, "#888"))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    ax.set_title("Vehicle trajectories (bottom-center, image space)", loc="left", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig
