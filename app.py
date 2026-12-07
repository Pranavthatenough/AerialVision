"""AerialVision Streamlit dashboard.

    streamlit run app.py
"""
from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import yaml
from shapely.geometry import Polygon

from src.config import PROJECT_ROOT, load_config
from src.detection.class_mapping import VEHICLE_CATEGORIES
from src.pipeline import VIDEO_EXTS, EmptyVideoError, FrameSource, Pipeline
from src.spatial.region_manager import RegionManager
from src.visualization import analytics as viz

st.set_page_config(page_title="AerialVision", page_icon="🛰️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
[data-testid="stMetricValue"] {font-size: 1.9rem; font-weight: 650;}
[data-testid="stMetric"] {background: rgba(42,111,219,0.06); border: 1px solid rgba(42,111,219,0.18);
  border-radius: 10px; padding: 0.7rem 0.9rem;}
.av-title {font-size: 2rem; font-weight: 750; letter-spacing: -0.02em; margin-bottom: 0;}
.av-sub {opacity: 0.7; margin-top: 0.1rem; margin-bottom: 1rem;}
.av-badge {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem;
  font-weight: 600; margin-right: 6px;}
.av-img {background:#fff3cd; color:#7a5b00; border:1px solid #f0d58a;}
.av-geo {background:#d8f3dc; color:#1b5e20; border:1px solid #95d5b2;}
</style>
""", unsafe_allow_html=True)

OUT_DIR = PROJECT_ROOT / "outputs"
SAMPLES = PROJECT_ROOT / "data" / "samples"
DEFAULT_POLY_YAML = """polygons:
  - id: zone_a
    name: Zone A
    points: [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]
  - id: zone_b
    name: Zone B
    points: [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]]
"""


# ------------------------------------------------------------------ helpers
@st.cache_resource(max_entries=2, show_spinner="Loading YOLOv8 model...")
def get_detector(weights: str, device: str, conf: float, iou: float, imgsz: int, include: tuple[str, ...]):
    from src.detection.detector import VehicleDetector

    return VehicleDetector(weights=weights, conf=conf, iou=iou, imgsz=imgsz, device=device, include=list(include))


@st.cache_data(max_entries=4, show_spinner=False)
def read_source_preview(source_str: str, mtime_ns: int):
    """Read the first frame and basic video metadata, cached by path and mtime."""
    source = Path(source_str)
    fs = FrameSource(source)
    frame = None
    for _, f in fs.frames():
        frame = f
        break
    if frame is None:
        raise EmptyVideoError(f"No readable frames found in {source.name}.")
    return frame, fs.width, fs.height, fs.fps, fs.n_frames


def persist_upload(uploaded_file, prefix: str, state_key: str) -> Path:
    """Write an uploaded file to temp storage only when the upload changes."""
    safe_name = Path(uploaded_file.name).name
    signature = (safe_name, uploaded_file.size, getattr(uploaded_file, "file_id", None))
    cached = st.session_state.get(state_key)
    target = Path(tempfile.gettempdir()) / f"{prefix}{safe_name}"
    if cached != (signature, str(target)) or not target.exists():
        target.write_bytes(uploaded_file.getvalue())
        st.session_state[state_key] = (signature, str(target))
    return target


def load_result(summary_path: Path) -> dict | None:
    try:
        return json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        st.warning(f"Could not load run summary `{summary_path.name}`: {e}")
        return None


def past_runs() -> list[Path]:
    reports_dir = OUT_DIR / "reports"
    if not reports_dir.exists():
        return []
    return sorted(reports_dir.glob("*_summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)


def safe_read_csv(path_str: str | None) -> pd.DataFrame:
    if not path_str:
        return pd.DataFrame()
    path = Path(path_str)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def render_plot(container, fig, empty_msg: str | None = None) -> None:
    if fig is None:
        if empty_msg:
            container.info(empty_msg)
        return
    try:
        container.pyplot(fig, width="stretch")
    finally:
        plt.close(fig)


def open_polygon_points(points: list) -> list:
    """Drop the closing vertex only if the ring is explicitly closed."""
    if len(points) > 1 and points[0] == points[-1]:
        return points[:-1]
    return points


def polygon_area(points: list) -> float:
    if len(points) < 3:
        return 0.0
    try:
        return float(Polygon(points).area)
    except Exception:  # noqa: BLE001
        return 0.0


def pluralize_category(cat: str) -> str:
    label = cat.capitalize()
    if label.endswith(("s", "x", "z", "ch", "sh")):
        return f"{label}es"
    return f"{label}s"


def geojson_center(fc: dict) -> tuple[float, float] | None:
    lons: list[float] = []
    lats: list[float] = []
    for feat in fc.get("features", []):
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") or []
        gtype = geom.get("type")
        rings = coords if gtype == "Polygon" else [r for poly in coords for r in poly] if gtype == "MultiPolygon" else []
        for ring in rings:
            for pt in open_polygon_points(ring):
                if len(pt) >= 2:
                    lons.append(float(pt[0]))
                    lats.append(float(pt[1]))
    if not lons:
        return None
    return sum(lons) / len(lons), sum(lats) / len(lats)


# ------------------------------------------------------------------ sidebar
base_cfg = load_config()
with st.sidebar:
    st.markdown("### ⚙️ Detection")
    weights = st.text_input(
        "Model weights",
        base_cfg["model"]["weights"],
        help="yolov8n.pt / yolov8s.pt (COCO) or your fine-tuned best.pt",
    )
    conf = st.slider("Confidence threshold", 0.05, 0.95, float(base_cfg["model"]["conf"]), 0.05)
    iou = st.slider("NMS IoU threshold", 0.1, 0.9, float(base_cfg["model"]["iou"]), 0.05)

    base_imgsz = int(base_cfg["model"]["imgsz"])
    imgsz_options = sorted({480, 640, 800, 960, 1120, 1280, 1536, base_imgsz})
    imgsz = st.select_slider("Inference size (px)", imgsz_options, value=base_imgsz)

    device_options = ["auto", "cpu", "cuda:0", "mps"]
    base_device = base_cfg["model"].get("device", "auto")
    if base_device not in device_options:
        device_options.append(base_device)
    device = st.selectbox("Device", device_options, index=device_options.index(base_device))

    include = st.multiselect("Vehicle classes", list(VEHICLE_CATEGORIES), base_cfg["classes"]["include"])
    if not include:
        st.caption("No classes selected — all vehicle classes will be included.")

    st.markdown("### 🎯 Tracking (ByteTrack)")
    track_buffer = st.slider("Occlusion buffer (frames)", 5, 120, int(base_cfg["tracking"]["track_buffer"]))
    min_track = st.slider("Min frames to count a track", 1, 30, int(base_cfg["tracking"]["min_track_frames"]))
    debounce = st.slider("Region entry debounce (frames)", 1, 15, int(base_cfg["counting"]["entry_debounce_frames"]))

    st.markdown("### ⚡ Performance")
    frame_skip = st.number_input("Process every Nth frame", 1, 10, int(base_cfg["video"]["frame_skip"]))
    max_frames = st.number_input("Max frames (0 = all)", 0, 100000, 0, step=100)

    st.markdown("### 🗺️ Regions")
    region_mode = st.radio("Region type", ["Grid", "Custom polygons"], horizontal=True)
    if region_mode == "Grid":
        c1, c2 = st.columns(2)
        rows = c1.number_input("Rows", 1, 6, int(base_cfg["regions"]["grid"]["rows"]))
        cols = c2.number_input("Cols", 1, 6, int(base_cfg["regions"]["grid"]["cols"]))
        region_cfg = {"mode": "grid", "grid": {"rows": int(rows), "cols": int(cols)}}
    else:
        poly_example = PROJECT_ROOT / "configs" / "regions_example.yaml"
        default_poly = poly_example.read_text(encoding="utf-8") if poly_example.exists() else DEFAULT_POLY_YAML
        poly_text = st.text_area("Polygons (YAML, normalized 0-1)", default_poly, height=260)
        try:
            parsed = yaml.safe_load(poly_text)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("polygons"), list) or not parsed["polygons"]:
                raise ValueError("YAML must contain a non-empty 'polygons' list.")
            region_cfg = {"mode": "polygons", "polygons": parsed["polygons"]}
        except Exception as e:  # noqa: BLE001
            st.error(f"Invalid polygon YAML: {e}")
            region_cfg = None

    st.markdown("### 🌐 GeoJSON coordinates")
    geo_mode = st.radio("Spatial mode", ["Image space", "Georeferenced (GCPs)"])
    gcp_path = None
    if geo_mode.startswith("Geo"):
        gcp_up = st.file_uploader("Ground control points (.yaml/.json)", type=["yaml", "yml", "json"])
        st.caption(
            "≥4 pixel↔lon/lat pairs. See configs/gcp_example.yaml. Without GCPs no GPS "
            "coordinates are produced."
        )
        if gcp_up is not None:
            gcp_path = persist_upload(gcp_up, "aerialvision_gcp_", "_cached_gcp")
        else:
            st.warning("Upload a GCP file to enable WGS84 output; otherwise runs use image space.")

overrides = {
    "model": {"weights": weights.strip(), "conf": conf, "iou": iou, "imgsz": int(imgsz), "device": device},
    "classes": {"include": include or list(VEHICLE_CATEGORIES)},
    "tracking": {"track_buffer": int(track_buffer), "min_track_frames": int(min_track)},
    "counting": {"entry_debounce_frames": int(debounce)},
    "video": {"frame_skip": int(frame_skip), "max_frames": int(max_frames) or None},
    "geo": {"mode": "georeferenced", "gcp_file": str(gcp_path)} if gcp_path else {"mode": "image", "gcp_file": None},
}
if region_cfg:
    overrides["regions"] = region_cfg

# -------------------------------------------------------------------- header
st.markdown('<p class="av-title">🛰️ AerialVision</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="av-sub">Drone-based vehicle detection (YOLOv8) · multi-object tracking (ByteTrack) · '
    "spatial & geospatial analytics</p>",
    unsafe_allow_html=True,
)

if "meta" not in st.session_state:
    runs = past_runs()
    st.session_state.meta = load_result(runs[0]) if runs else None

tab_ov, tab_vid, tab_sp, tab_geo, tab_an = st.tabs(
    ["📊 Overview", "🎬 Video Analysis", "🗺️ Spatial Analytics", "🌐 GeoJSON Export", "📈 Analytics"]
)

# ------------------------------------------------------------ VIDEO ANALYSIS
with tab_vid:
    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("1 · Input footage")
        up = st.file_uploader("Upload drone video", type=[e.strip(".") for e in VIDEO_EXTS])
        samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower() in VIDEO_EXTS) if SAMPLES.exists() else []
        sample = st.selectbox("…or pick a sample from data/samples", ["—"] + [p.name for p in samples])
        seq_dir = st.text_input("…or a folder of frames (e.g. a VisDrone-MOT sequence)", "")

        source: Path | None = None
        if up is not None:
            source = persist_upload(up, "aerialvision_upload_", "_cached_video")
        elif sample != "—":
            source = SAMPLES / sample
        elif seq_dir.strip():
            source = Path(seq_dir.strip()).expanduser()

        if source is not None and region_cfg:
            try:
                if not source.exists():
                    raise FileNotFoundError(f"Path not found: {source}")
                f0, w, h, fps, n_frames = read_source_preview(str(source), source.stat().st_mtime_ns)
                cfg_prev = load_config(None, overrides)
                rm = RegionManager.from_config(cfg_prev, w, h)
                st.image(
                    viz.region_preview(f0, rm),
                    caption=f"{w}×{h} · {fps:.1f} fps · {n_frames or '?'} frames · region preview",
                    width="stretch",
                )
            except (FileNotFoundError, EmptyVideoError, ValueError, OSError) as e:
                st.error(f"Cannot use this input: {e}")
                source = None

        run = st.button(
            "▶ Start processing",
            type="primary",
            disabled=source is None or region_cfg is None or not weights.strip(),
            width="stretch",
        )

    with right:
        st.subheader("2 · Annotated output")
        if run and source is not None:
            try:
                cfg = load_config(None, overrides)
                det = get_detector(
                    cfg["model"]["weights"],
                    cfg["model"]["device"],
                    cfg["model"]["conf"],
                    cfg["model"]["iou"],
                    cfg["model"]["imgsz"],
                    tuple(cfg["classes"]["include"]),
                )
                bar = st.progress(0.0, text="Starting…")

                def cb(i: int, n: int | None, fps: float) -> None:
                    if n:
                        frac = max(0.0, min(i / n, 1.0))
                        bar.progress(frac, text=f"Frame {i}/{n} · {fps:.1f} processed fps")
                    else:
                        bar.progress(0.0, text=f"Frame {i} · {fps:.1f} processed fps")

                vid = source.stem.removeprefix("aerialvision_upload_")
                res = Pipeline(cfg, detector=det).run(source, OUT_DIR, vid, cb)
                bar.progress(1.0, text=f"Done in {res.processing_time_s}s ({res.processing_fps} fps on {res.device})")
                for w_msg in res.warnings:
                    st.warning(w_msg)
                st.session_state.meta = load_result(Path(res.paths["summary_json"]))
                st.success(f"Processed {res.frames_processed} frames. {res.summary['unique_vehicles']} unique vehicles.")
            except (FileNotFoundError, EmptyVideoError, ValueError) as e:
                st.error(str(e))
            except Exception as e:  # noqa: BLE001
                st.exception(e)

        meta = st.session_state.meta
        video_path = Path(meta["paths"]["video"]) if meta and meta.get("paths", {}).get("video") else None
        if video_path and video_path.exists():
            st.video(str(video_path))
            st.caption(f"Run: **{meta['video_id']}** · {meta['processed_at']}")
        elif not run:
            st.info("Upload a video and press **Start processing**.")

    runs = past_runs()
    if runs:
        run_map = {p.name.removesuffix("_summary.json"): p for p in runs}
        with st.expander("Load a previous run"):
            choice = st.selectbox("Saved runs", list(run_map))
            if st.button("Load"):
                loaded = load_result(run_map[choice])
                if loaded is not None:
                    st.session_state.meta = loaded
                    st.rerun()

meta = st.session_state.meta

# ----------------------------------------------------------------- OVERVIEW
with tab_ov:
    if not meta:
        st.info("No results yet. Process a video in **Video Analysis**.")
    else:
        s = meta["summary"]
        cc = s.get("class_counts", {})
        is_geo = meta.get("config", {}).get("geo", {}).get("mode") == "georeferenced"
        st.markdown(
            f"**Video:** `{meta['video_id']}` &nbsp; "
            f"<span class='av-badge {'av-geo' if is_geo else 'av-img'}'>"
            f"{'WGS84 georeferenced' if is_geo else 'Image-space coordinates (not GPS)'}</span>",
            unsafe_allow_html=True,
        )
        c = st.columns(4)
        c[0].metric("Unique vehicles", s["unique_vehicles"], help="Distinct track IDs (Mode 1)")
        c[1].metric("Region entry events", s["total_entry_events"], help="Mode 2: every entry, re-entries included")
        c[2].metric("Spatial regions", len(s["regions"]))
        c[3].metric(
            "Processing time",
            f"{meta['processing_time_s']} s",
            help=f"{meta['processing_fps']} processed fps on {meta['device']}",
        )

        cats = list(VEHICLE_CATEGORIES)
        for start in range(0, len(cats), 6):
            row_cats = cats[start : start + 6]
            cols = st.columns(len(row_cats))
            for col, cat in zip(cols, row_cats):
                col.metric(pluralize_category(cat), cc.get(cat, 0))

        st.caption(
            f"{meta['frames_processed']} of {meta['frames_read']} frames processed · "
            f"{meta['width']}×{meta['height']} @ {meta['source_fps']} fps · "
            f"{s['tracks_filtered_as_noise']} short tracks "
            f"(< {meta['config']['tracking']['min_track_frames']} frames) excluded as noise · "
            f"model `{meta['config']['model']['weights']}`"
        )
        st.info(
            "**Unique vehicles** counts each tracking ID once. **Entry events** count every time a vehicle "
            "enters a region, so a vehicle that leaves and returns is counted again there. A vehicle that "
            "crosses several regions counts once in each, so per-region unique counts can add up to more "
            "than the video total."
        )

# ------------------------------------------------------- SPATIAL ANALYTICS
with tab_sp:
    if not meta:
        st.info("No results yet.")
    else:
        names = {r["region_id"]: r["region_name"] for r in meta["regions"]}
        df = viz.region_frame(meta["summary"], names)
        area = {r["region_id"]: polygon_area(r["polygon_norm"]) for r in meta["regions"]}
        df["area_fraction"] = df["region_id"].map(area)

        c1, c2 = st.columns([1.2, 1])
        with c1:
            try:
                src = Path(meta["source"])
                if not src.exists():
                    raise FileNotFoundError
                f0, *_ = read_source_preview(str(src), src.stat().st_mtime_ns)
                rm = RegionManager(
                    [
                        {
                            "id": r["region_id"],
                            "name": r["region_name"],
                            "points": open_polygon_points(r["polygon_norm"]),
                        }
                        for r in meta["regions"]
                    ],
                    meta["width"],
                    meta["height"],
                )
                st.image(
                    viz.region_preview(f0, rm, meta["summary"]),
                    width="stretch",
                    caption="Region boundaries with unique / entry counts",
                )
            except Exception:  # noqa: BLE001
                st.caption("Source footage no longer available for preview.")
        with c2:
            if not df.empty:
                render_plot(c2, viz.plot_region_counts(df))
                render_plot(c2, viz.plot_density(df))
            else:
                c2.info("No region statistics available.")

        empty_class_cols = [
            col
            for col in df.columns
            if col.endswith("_count") and col.split("_")[0] in VEHICLE_CATEGORIES and df[col].sum() == 0
        ]
        st.dataframe(df.drop(columns=empty_class_cols), width="stretch", hide_index=True)

# ---------------------------------------------------------- GEOJSON EXPORT
with tab_geo:
    if not meta:
        st.info("No results yet.")
    else:
        p = meta.get("paths", {})
        geo_file = Path(p["geojson"]) if p.get("geojson") else None
        if not geo_file or not geo_file.exists():
            st.error("GeoJSON output file is missing for this run.")
        else:
            fc = json.loads(geo_file.read_text(encoding="utf-8"))
            av = fc.get("aerialvision", {})
            if av.get("coordinate_space") == "WGS84":
                g = av.get("georeferencing", {})
                st.success(
                    f"Georeferenced to WGS84 (EPSG:4326) from {g.get('n_gcps', '?')} ground control points · "
                    f"reprojection RMSE {g.get('rmse_m', '?')} m"
                )
                if g.get("warning"):
                    st.warning(g["warning"])

                center = geojson_center(fc)
                if center is not None:
                    try:
                        import pydeck as pdk

                        fc_map = copy.deepcopy(fc)
                        for feat in fc_map.get("features", []):
                            props = feat.setdefault("properties", {})
                            cnt = int(props.get("unique_vehicle_count", 0))
                            props["_fill_alpha"] = min(220, 40 + cnt * 8)

                        lon, lat = center
                        st.pydeck_chart(
                            pdk.Deck(
                                layers=[
                                    pdk.Layer(
                                        "GeoJsonLayer",
                                        fc_map,
                                        pickable=True,
                                        stroked=True,
                                        filled=True,
                                        get_fill_color="[42, 111, 219, properties._fill_alpha]",
                                        get_line_color=[42, 111, 219],
                                        line_width_min_pixels=2,
                                    )
                                ],
                                initial_view_state=pdk.ViewState(longitude=lon, latitude=lat, zoom=17),
                                tooltip={
                                    "text": "{region_name}\nunique: {unique_vehicle_count}\nentries: {region_entry_count}"
                                },
                            )
                        )
                    except ImportError:
                        st.info("Install `pydeck` to preview georeferenced polygons on an interactive map.")
            else:
                st.warning(
                    "**Image-space GeoJSON.** Coordinates are normalized image positions "
                    "(x = u/width, y = v/height, origin top-left). They are *not* GPS coordinates; a GIS "
                    "viewer will draw them near 0°,0°, which is meaningless. Upload ground control points "
                    "in the sidebar to export true WGS84 coordinates."
                )

            c1, c2, c3, c4 = st.columns(4)
            c1.download_button(
                "⬇ GeoJSON",
                geo_file.read_bytes(),
                geo_file.name,
                "application/geo+json",
                width="stretch",
            )
            tracks_file = Path(p["tracks_csv"]) if p.get("tracks_csv") else None
            if tracks_file and tracks_file.exists():
                c2.download_button(
                    "⬇ Tracking CSV",
                    tracks_file.read_bytes(),
                    tracks_file.name,
                    "text/csv",
                    width="stretch",
                )
            regions_file = Path(p["regions_csv"]) if p.get("regions_csv") else None
            if regions_file and regions_file.exists():
                c3.download_button(
                    "⬇ Region stats CSV",
                    regions_file.read_bytes(),
                    regions_file.name,
                    "text/csv",
                    width="stretch",
                )
            video_file = Path(p["video"]) if p.get("video") else None
            if video_file and video_file.exists():
                c4.download_button(
                    "⬇ Annotated video",
                    video_file.read_bytes(),
                    video_file.name,
                    "video/mp4",
                    width="stretch",
                )

            v = meta.get("geojson_validation", {})
            st.caption(
                f"Validated with GeoPandas/Shapely: {v.get('n_features', '?')} polygons, "
                f"all valid = {v.get('all_valid', '?')}"
            )
            st.json(fc, expanded=False)

# --------------------------------------------------------------- ANALYTICS
with tab_an:
    if not meta:
        st.info("No results yet.")
    else:
        s = meta["summary"]
        names = {r["region_id"]: r["region_name"] for r in meta["regions"]}
        df = viz.region_frame(s, names)

        c1, c2 = st.columns(2)
        render_plot(c1, viz.plot_region_counts(df) if not df.empty else None, "No region counts available.")
        render_plot(c2, viz.plot_class_distribution(s["class_counts"]))

        c1, c2 = st.columns(2)
        render_plot(c1, viz.plot_region_class_stack(df) if not df.empty else None, "No region class breakdown available.")
        entries = safe_read_csv(meta.get("paths", {}).get("entries_csv"))
        fig_entries = viz.plot_entries_over_time(entries, list(s["regions"])) if not entries.empty else None
        render_plot(c2, fig_entries, "No entry events recorded.")

        tracks = safe_read_csv(meta.get("paths", {}).get("tracks_csv"))
        if not tracks.empty:
            c1, c2 = st.columns([1.2, 1])
            render_plot(c1, viz.plot_trajectories(tracks, meta["width"], meta["height"]))
            with c2:
                st.markdown("**Entry statistics by transition**")
                if not entries.empty:
                    tr = (
                        entries.fillna({"from_region": "(first seen)"})
                        .groupby(["from_region", "region_id"])
                        .size()
                        .reset_index(name="entries")
                        .sort_values("entries", ascending=False)
                    )
                    st.dataframe(tr, hide_index=True, width="stretch")
                else:
                    st.caption("No region transitions recorded.")

                dwell = tracks.groupby("track_id")["frame"].count()
                st.markdown("**Track length (processed frames)**")
                st.dataframe(dwell.describe().round(1).to_frame(name="frames").T, hide_index=True, width="stretch")
        else:
            st.info("No tracking records available for this run.")