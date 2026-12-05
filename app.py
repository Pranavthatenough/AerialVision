"""AerialVision Streamlit dashboard.

    streamlit run app.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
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


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading YOLOv8 model...")
def get_detector(weights: str, device: str, conf: float, iou: float, imgsz: int, include: tuple):
    from src.detection.detector import VehicleDetector

    return VehicleDetector(weights=weights, conf=conf, iou=iou, imgsz=imgsz, device=device, include=list(include))


def first_frame(source: Path):
    for _, f in FrameSource(source).frames():
        return f
    return None


def load_result(summary_path: Path) -> dict:
    meta = json.loads(summary_path.read_text())
    return meta


def past_runs():
    return sorted((OUT_DIR / "reports").glob("*_summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)


# ------------------------------------------------------------------ sidebar
base_cfg = load_config()
with st.sidebar:
    st.markdown("### ⚙️ Detection")
    weights = st.text_input("Model weights", base_cfg["model"]["weights"],
                            help="yolov8n.pt / yolov8s.pt (COCO) or your fine-tuned best.pt")
    conf = st.slider("Confidence threshold", 0.05, 0.95, float(base_cfg["model"]["conf"]), 0.05)
    iou = st.slider("NMS IoU threshold", 0.1, 0.9, float(base_cfg["model"]["iou"]), 0.05)
    imgsz = st.select_slider("Inference size (px)", [480, 640, 800, 960, 1120, 1280, 1536],
                             int(base_cfg["model"]["imgsz"]))
    device = st.selectbox("Device", ["auto", "cpu", "cuda:0", "mps"])
    include = st.multiselect("Vehicle classes", list(VEHICLE_CATEGORIES), base_cfg["classes"]["include"])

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
        default_poly = (PROJECT_ROOT / "configs" / "regions_example.yaml").read_text()
        poly_text = st.text_area("Polygons (YAML, normalized 0-1)", default_poly, height=260)
        try:
            region_cfg = {"mode": "polygons", "polygons": yaml.safe_load(poly_text)["polygons"]}
        except Exception as e:  # noqa: BLE001
            st.error(f"Invalid polygon YAML: {e}")
            region_cfg = None

    st.markdown("### 🌐 GeoJSON coordinates")
    geo_mode = st.radio("Spatial mode", ["Image space", "Georeferenced (GCPs)"])
    gcp_path = None
    if geo_mode.startswith("Geo"):
        gcp_up = st.file_uploader("Ground control points (.yaml/.json)", type=["yaml", "yml", "json"])
        st.caption("≥4 pixel↔lon/lat pairs. See configs/gcp_example.yaml. Without GCPs no GPS "
                   "coordinates are produced.")
        if gcp_up is not None:
            gcp_path = Path(tempfile.gettempdir()) / f"aerialvision_{gcp_up.name}"
            gcp_path.write_bytes(gcp_up.getvalue())

overrides = {
    "model": {"weights": weights, "conf": conf, "iou": iou, "imgsz": int(imgsz), "device": device},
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
st.markdown('<p class="av-sub">Drone-based vehicle detection (YOLOv8) · multi-object tracking (ByteTrack) · '
            'spatial & geospatial analytics</p>', unsafe_allow_html=True)

if "meta" not in st.session_state:
    runs = past_runs()
    st.session_state.meta = load_result(runs[0]) if runs else None

tab_ov, tab_vid, tab_sp, tab_geo, tab_an = st.tabs(
    ["📊 Overview", "🎬 Video Analysis", "🗺️ Spatial Analytics", "🌐 GeoJSON Export", "📈 Analytics"])

# ------------------------------------------------------------ VIDEO ANALYSIS
with tab_vid:
    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("1 · Input footage")
        up = st.file_uploader("Upload drone video", type=[e.strip(".") for e in VIDEO_EXTS])
        samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower() in VIDEO_EXTS)
        sample = st.selectbox("…or pick a sample from data/samples", ["—"] + [p.name for p in samples])
        seq_dir = st.text_input("…or a folder of frames (e.g. a VisDrone-MOT sequence)", "")
        source = None
        if up is not None:
            tmp = Path(tempfile.gettempdir()) / f"aerialvision_upload_{up.name}"
            tmp.write_bytes(up.getvalue())
            source = tmp
        elif sample != "—":
            source = SAMPLES / sample
        elif seq_dir.strip():
            source = Path(seq_dir.strip())

        if source is not None and region_cfg:
            try:
                fs = FrameSource(source)
                f0 = first_frame(source)
                cfg_prev = load_config(None, overrides)
                rm = RegionManager.from_config(cfg_prev, fs.width, fs.height)
                st.image(viz.region_preview(f0, rm), caption=f"{fs.width}×{fs.height} · {fs.fps:.1f} fps · "
                         f"{fs.n_frames or '?'} frames · region preview", width="stretch")
            except (FileNotFoundError, EmptyVideoError, ValueError) as e:
                st.error(f"Cannot use this input: {e}")
                source = None
        run = st.button("▶ Start processing", type="primary", disabled=source is None or region_cfg is None,
                        width="stretch")

    with right:
        st.subheader("2 · Annotated output")
        if run and source is not None:
            try:
                cfg = load_config(None, overrides)
                det = get_detector(cfg["model"]["weights"], cfg["model"]["device"], cfg["model"]["conf"],
                                   cfg["model"]["iou"], cfg["model"]["imgsz"], tuple(cfg["classes"]["include"]))
                bar = st.progress(0.0, text="Starting…")

                def cb(i, n, fps):
                    if n:
                        bar.progress(min(i / n, 1.0), text=f"Frame {i}/{n} · {fps:.1f} processed fps")

                vid = source.stem.replace("aerialvision_upload_", "")
                res = Pipeline(cfg, detector=det).run(source, OUT_DIR, vid, cb)
                bar.progress(1.0, text=f"Done in {res.processing_time_s}s ({res.processing_fps} fps on {res.device})")
                for w in res.warnings:
                    st.warning(w)
                st.session_state.meta = load_result(Path(res.paths["summary_json"]))
                st.success(f"Processed {res.frames_processed} frames. {res.summary['unique_vehicles']} unique vehicles.")
            except (FileNotFoundError, EmptyVideoError, ValueError) as e:
                st.error(str(e))
            except Exception as e:  # noqa: BLE001
                st.exception(e)
        meta = st.session_state.meta
        if meta and meta["paths"].get("video") and Path(meta["paths"]["video"]).exists():
            st.video(str(meta["paths"]["video"]))
            st.caption(f"Run: **{meta['video_id']}** · {meta['processed_at']}")
        elif not run:
            st.info("Upload a video and press **Start processing**.")

    runs = past_runs()
    if runs:
        with st.expander("Load a previous run"):
            choice = st.selectbox("Saved runs", [p.name.replace("_summary.json", "") for p in runs])
            if st.button("Load"):
                st.session_state.meta = load_result(OUT_DIR / "reports" / f"{choice}_summary.json")
                st.rerun()

meta = st.session_state.meta

# ----------------------------------------------------------------- OVERVIEW
with tab_ov:
    if not meta:
        st.info("No results yet. Process a video in **Video Analysis**.")
    else:
        s = meta["summary"]
        cc = s["class_counts"]
        is_geo = meta["config"]["geo"]["mode"] == "georeferenced"
        st.markdown(f"**Video:** `{meta['video_id']}` &nbsp; "
                    f"<span class='av-badge {'av-geo' if is_geo else 'av-img'}'>"
                    f"{'WGS84 georeferenced' if is_geo else 'Image-space coordinates (not GPS)'}</span>",
                    unsafe_allow_html=True)
        c = st.columns(4)
        c[0].metric("Unique vehicles", s["unique_vehicles"], help="Distinct track IDs (Mode 1)")
        c[1].metric("Region entry events", s["total_entry_events"], help="Mode 2: every entry, re-entries included")
        c[2].metric("Spatial regions", len(s["regions"]))
        c[3].metric("Processing time", f"{meta['processing_time_s']} s",
                    help=f"{meta['processing_fps']} processed fps on {meta['device']}")
        c = st.columns(6)
        for col, cat in zip(c, VEHICLE_CATEGORIES):
            col.metric(cat.capitalize() + ("s" if cat != "bus" else "es"), cc.get(cat, 0))
        st.caption(f"{meta['frames_processed']} of {meta['frames_read']} frames processed · "
                   f"{meta['width']}×{meta['height']} @ {meta['source_fps']} fps · "
                   f"{s['tracks_filtered_as_noise']} short tracks (< {meta['config']['tracking']['min_track_frames']} "
                   f"frames) excluded as noise · model `{meta['config']['model']['weights']}`")
        st.info("**Unique vehicles** counts each tracking ID once. **Entry events** count every time a vehicle "
                "enters a region, so a vehicle that leaves and returns is counted again there. A vehicle that "
                "crosses several regions counts once in each, so per-region unique counts can add up to more "
                "than the video total.")

# ------------------------------------------------------- SPATIAL ANALYTICS
with tab_sp:
    if not meta:
        st.info("No results yet.")
    else:
        names = {r["region_id"]: r["region_name"] for r in meta["regions"]}
        df = viz.region_frame(meta["summary"], names)
        area = {r["region_id"]: Polygon(r["polygon_norm"]).area for r in meta["regions"]}
        df["area_fraction"] = df["region_id"].map(area)
        c1, c2 = st.columns([1.2, 1])
        with c1:
            try:
                src = Path(meta["source"])
                f0 = first_frame(src)
                rm = RegionManager([{"id": r["region_id"], "name": r["region_name"], "points": r["polygon_norm"][:-1]}
                                    for r in meta["regions"]], meta["width"], meta["height"])
                st.image(viz.region_preview(f0, rm, meta["summary"]), width="stretch",
                         caption="Region boundaries with unique / entry counts")
            except Exception:  # noqa: BLE001
                st.caption("Source footage no longer available for preview.")
        with c2:
            st.pyplot(viz.plot_region_counts(df), width="stretch")
            st.pyplot(viz.plot_density(df), width="stretch")
        show = df.drop(columns=[c for c in df.columns if c.endswith("_count") and c.split("_")[0] in VEHICLE_CATEGORIES
                                and df[c].sum() == 0])
        st.dataframe(show, width="stretch", hide_index=True)

# ---------------------------------------------------------- GEOJSON EXPORT
with tab_geo:
    if not meta:
        st.info("No results yet.")
    else:
        p = meta["paths"]
        fc = json.loads(Path(p["geojson"]).read_text())
        av = fc.get("aerialvision", {})
        if av.get("coordinate_space") == "WGS84":
            g = av["georeferencing"]
            st.success(f"Georeferenced to WGS84 (EPSG:4326) from {g['n_gcps']} ground control points · "
                       f"reprojection RMSE {g['rmse_m']} m")
            if g.get("warning"):
                st.warning(g["warning"])
            import pydeck as pdk

            lon = sum(fc["features"][0]["geometry"]["coordinates"][0][i][0] for i in range(4)) / 4
            lat = sum(fc["features"][0]["geometry"]["coordinates"][0][i][1] for i in range(4)) / 4
            st.pydeck_chart(pdk.Deck(
                layers=[pdk.Layer("GeoJsonLayer", fc, pickable=True, stroked=True, filled=True,
                                  get_fill_color="[42, 111, 219, 40 + properties.unique_vehicle_count * 8]",
                                  get_line_color=[42, 111, 219], line_width_min_pixels=2)],
                initial_view_state=pdk.ViewState(longitude=lon, latitude=lat, zoom=17),
                tooltip={"text": "{region_name}\nunique: {unique_vehicle_count}\nentries: {region_entry_count}"}))
        else:
            st.warning("**Image-space GeoJSON.** Coordinates are normalized image positions "
                       "(x = u/width, y = v/height, origin top-left). They are *not* GPS coordinates; a GIS "
                       "viewer will draw them near 0°,0°, which is meaningless. Upload ground control points "
                       "in the sidebar to export true WGS84 coordinates.")
        c1, c2, c3, c4 = st.columns(4)
        c1.download_button("⬇ GeoJSON", Path(p["geojson"]).read_bytes(), Path(p["geojson"]).name,
                           "application/geo+json", width="stretch")
        c2.download_button("⬇ Tracking CSV", Path(p["tracks_csv"]).read_bytes(), Path(p["tracks_csv"]).name,
                           "text/csv", width="stretch")
        c3.download_button("⬇ Region stats CSV", Path(p["regions_csv"]).read_bytes(), Path(p["regions_csv"]).name,
                           "text/csv", width="stretch")
        if p.get("video") and Path(p["video"]).exists():
            c4.download_button("⬇ Annotated video", Path(p["video"]).read_bytes(), Path(p["video"]).name,
                               "video/mp4", width="stretch")
        v = meta.get("geojson_validation", {})
        st.caption(f"Validated with GeoPandas/Shapely: {v.get('n_features')} polygons, all valid = {v.get('all_valid')}")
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
        c1.pyplot(viz.plot_region_counts(df), width="stretch")
        c2.pyplot(viz.plot_class_distribution(s["class_counts"]), width="stretch")
        c1, c2 = st.columns(2)
        c1.pyplot(viz.plot_region_class_stack(df), width="stretch")
        entries = pd.read_csv(meta["paths"]["entries_csv"])
        fig = viz.plot_entries_over_time(entries, list(s["regions"]))
        if fig is not None:
            c2.pyplot(fig, width="stretch")
        else:
            c2.info("No entry events recorded.")
        tracks = pd.read_csv(meta["paths"]["tracks_csv"])
        if not tracks.empty:
            c1, c2 = st.columns([1.2, 1])
            c1.pyplot(viz.plot_trajectories(tracks, meta["width"], meta["height"]), width="stretch")
            with c2:
                st.markdown("**Entry statistics by transition**")
                if not entries.empty:
                    tr = (entries.fillna({"from_region": "(first seen)"})
                          .groupby(["from_region", "region_id"]).size().reset_index(name="entries")
                          .sort_values("entries", ascending=False))
                    st.dataframe(tr, hide_index=True, width="stretch")
                dwell = tracks.groupby("track_id").agg(frames=("frame", "count"),
                                                      category=("category", lambda x: x.mode().iat[0]))
                st.markdown("**Track length (processed frames)**")
                st.dataframe(dwell["frames"].describe().round(1).to_frame().T, hide_index=True,
                             width="stretch")
