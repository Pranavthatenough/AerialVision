# AerialVision

**Drone-based vehicle detection, multi-object tracking and geospatial analytics**
YOLOv8 · ByteTrack · Shapely/GeoPandas · Streamlit

AerialVision takes drone footage, detects motorised vehicles with YOLOv8, follows each one across
frames with ByteTrack, assigns it to user-defined spatial regions using the bottom-center of its
bounding box, and reports **unique vehicle counts** and **region entry events** per region, as an
annotated video, CSV tracking records, and a validated GeoJSON FeatureCollection, in either
image-space or true WGS84 coordinates.

---

## Contents
1. [Problem and objectives](#1-problem-and-objectives)
2. [Architecture](#2-architecture)
3. [Project structure](#3-project-structure)
4. [Installation](#4-installation)
5. [Dataset: VisDrone](#5-dataset-visdrone)
6. [Running it](#6-running-it)
7. [Methodology](#7-methodology)
8. [Outputs](#8-outputs)
9. [Testing and evaluation](#9-testing-and-evaluation)
10. [Measured results](#10-measured-results)
11. [Limitations](#11-limitations)
12. [Future work](#12-future-work)

---

## 1. Problem and objectives

Counting traffic from a drone sounds simple ("count the boxes"), but three problems make naive
approaches wrong:

* **Double counting.** A car visible for 100 frames is one car, not 100 detections.
* **Small objects.** From 50-100 m altitude, cars are 15-40 px wide; COCO-trained detectors were
  trained on street-level photos and miss many of them.
* **Pixels are not places.** Image coordinates are not GPS. Any "geospatial" output has to either say
  so honestly or be properly georeferenced.

Objectives: detect vehicles (car, van, truck, bus, motorcycle, tricycle); give each a persistent ID;
count unique vehicles without double counting; count them per configurable region (grid or polygons);
record region entries including re-entries; export GeoJSON (image space or WGS84); deliver an
annotated video, CSVs and a dashboard; evaluate with standard detection and MOT metrics.

## 2. Architecture

```
 video file / VisDrone-MOT frame folder
        │  FrameSource (streams one frame at a time; never loads the whole video)
        ▼
 VehicleDetector ── YOLOv8, filtered to vehicle classes by NAME (class_mapping.py)
        │  Detections(xyxy, conf, category)
        ▼
 VehicleTracker ─── ByteTrack (Ultralytics implementation, fed our own detections)
        │  Tracks(xyxy, track_id, conf, category)
        ▼
 bottom-center anchor ─▶ RegionManager (Shapely point-in-polygon)
        │  region_id per track per frame
        ▼
 VehicleCounter ─── unique-per-ID + debounced entry events + noise filtering
        │
        ├──▶ TrajectoryStore ──▶ tracks CSV (streamed) + MOT txt
        ├──▶ FrameAnnotator ───▶ annotated MP4 (H.264 via ffmpeg)
        └──▶ GeoJSON exporter ─▶ image-space or WGS84 (Georeferencer, GCP homography)
                                     │
                              Streamlit dashboard
```

```mermaid
flowchart TD
    A[Drone video / MOT frames] --> B[FrameSource<br/>streaming, frame skip]
    B --> C[VehicleDetector<br/>YOLOv8 + name-based class map]
    C --> D[VehicleTracker<br/>ByteTrack]
    D --> E[Bottom-center anchor]
    E --> F[RegionManager<br/>grid / polygons]
    F --> G[VehicleCounter<br/>unique IDs · debounced entries · noise filter]
    D --> H[TrajectoryStore<br/>trails · CSV · MOT txt]
    G --> I[GeoJSON exporter]
    J[Georeferencer<br/>GCP homography] -.optional.-> I
    G --> K[FrameAnnotator]
    H --> K
    K --> L[Annotated MP4]
    I --> M[GeoJSON]
    G --> N[Region CSV / summary JSON]
    L & M & N --> O[Streamlit dashboard]
```

Every stage is a separate class with plain NumPy inputs/outputs, so each can be unit-tested alone
(the pipeline tests replace YOLO with a fake detector).

## 3. Project structure

```
AerialVision/
├── app.py                     Streamlit dashboard
├── config.yaml                all tunable parameters (defaults live in src/config.py)
├── configs/
│   ├── regions_example.yaml   custom polygon regions
│   └── gcp_example.yaml       ground control points (synthetic example)
├── src/
│   ├── config.py              load/merge/validate configuration
│   ├── pipeline.py            end-to-end orchestration, FrameSource, outputs
│   ├── detection/             class_mapping.py, detector.py
│   ├── tracking/              tracker.py (ByteTrack), trajectory.py (history, trails, CSV)
│   ├── spatial/               region_manager.py, vehicle_counter.py, georeferencing.py
│   ├── geojson/               exporter.py (build + validate)
│   └── visualization/         annotator.py (OpenCV), analytics.py (Matplotlib)
├── scripts/
│   ├── check_env.py           Phase 1 environment check (+ YOLO smoke test)
│   ├── prepare_dataset.py     VisDrone-DET → vehicle-only YOLO dataset
│   ├── detect.py              detection-only inference on images/video
│   ├── run_pipeline.py        full pipeline from the CLI
│   ├── train.py               optional fine-tuning on VisDrone
│   └── evaluate.py            detection mAP + tracking MOTA/IDF1
├── tests/                     pytest suite (73 tests)
├── notebooks/experimentation.ipynb
├── docs/TECHNICAL_REPORT.md
├── data/{raw,processed,samples}/
├── models/
└── outputs/{videos,geojson,reports,tracking}/
```

## 4. Installation

Python 3.10-3.13. Commands are shown for **Windows (PowerShell)** and **macOS/Linux**.

```bash
git clone <your-repo-url> AerialVision && cd AerialVision

# 1. virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
source .venv/bin/activate           # macOS / Linux

# 2. PyTorch for your hardware (pick ONE)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu     # CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # NVIDIA GPU
pip install torch torchvision                                                       # macOS (MPS)

# 3. everything else
pip install -r requirements.txt

# 4. verify (downloads yolov8n.pt into models/ and runs one inference)
python scripts/check_env.py --yolo
pytest -q
```

ffmpeg is recommended (the annotated video is re-encoded to H.264 so browsers can play it):
`winget install ffmpeg` · `brew install ffmpeg` · `sudo apt install ffmpeg`.

## 5. Dataset: VisDrone

Official site: <https://aiskyeye.com/> · downloads and docs: <https://github.com/VisDrone/VisDrone-Dataset>

| Subset | Content | Use here |
|---|---|---|
| **VisDrone2019-DET** | 10,209 still images (6,471 train / 548 val / 1,610 test-dev / 1,580 test-challenge) | Train / evaluate the **detector** |
| VisDrone2019-VID | 79 video clips with per-frame boxes | (not needed) |
| **VisDrone2019-MOT** | 96 sequences (56 train / 7 val / 17 test-dev / 16 test-challenge) with track IDs | Evaluate the **tracker**; demo footage |

**Download.** DET train/val/test-dev are mirrored by Ultralytics and download directly:

```bash
cd data/raw
curl -LO https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip   # ~1.4 GB
curl -LO https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip     # ~80 MB
curl -LO https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip
```

VisDrone2019-MOT (train / val / test-dev) is only on the Google Drive / Baidu links in the official
GitHub README. Download `VisDrone2019-MOT-val.zip` there. Unzip everything into `data/raw/`:

```
data/raw/
├── VisDrone2019-DET-train/{images,annotations}
├── VisDrone2019-DET-val/{images,annotations}
├── VisDrone2019-DET-test-dev/{images,annotations}
└── VisDrone2019-MOT-val/{sequences/<seq>/0000001.jpg..., annotations/<seq>.txt}
```

**Annotation formats** (comma-separated, one object per line):

```
DET : bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion
MOT : frame_index, target_id, bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion
```

`score` is 1 for boxes that count in evaluation and 0 for ignored ones. `object_category`:

| ID | VisDrone class | AerialVision category |
|---|---|---|
| 0 | ignored region | *excluded* (used as an ignore mask in MOT evaluation) |
| 1 | pedestrian | *excluded* |
| 2 | people | *excluded* |
| 3 | bicycle | *excluded* (non-motor) |
| 4 | car | **car** |
| 5 | van | **van** |
| 6 | truck | **truck** |
| 7 | tricycle | **tricycle** |
| 8 | awning-tricycle | **tricycle** |
| 9 | bus | **bus** |
| 10 | motor | **motorcycle** |
| 11 | others | *excluded* |

**Never mapped by ID.** COCO weights say `car=2, motorcycle=3, bus=5, truck=7`; Ultralytics' VisDrone YAML
says `car=3, van=4 ... motor=9`; raw VisDrone says `car=4`. `class_mapping.py` maps the *names* exposed
by whichever model is loaded, so swapping weights can never silently relabel pedestrians as cars.
Note COCO has no `van` or `tricycle`; those counts stay 0 until you fine-tune on VisDrone.

**Prepare a vehicle-only YOLO dataset:**

```bash
python scripts/prepare_dataset.py --stats-only     # print class statistics
python scripts/prepare_dataset.py                  # writes data/processed/visdrone_vehicles/{images,labels}/{train,val,test} + data.yaml
```

## 6. Running it

```bash
# detection only (Phase 3): annotated images + detections.csv
python scripts/detect.py --source data/raw/VisDrone2019-DET-val/images --limit 20

# full pipeline on a video or a VisDrone-MOT sequence folder
python scripts/run_pipeline.py --source data/samples/my_clip.mp4
python scripts/run_pipeline.py --source data/raw/VisDrone2019-MOT-val/sequences/uav0000086_00000_v --rows 3 --cols 3
python scripts/run_pipeline.py --source clip.mp4 --regions configs/regions_example.yaml
python scripts/run_pipeline.py --source clip.mp4 --geo-gcp my_gcps.yaml      # WGS84 GeoJSON

# dashboard
streamlit run app.py
```

Speed knobs (all in `config.yaml` or the sidebar): `video.frame_skip`, `model.imgsz`,
`model.weights` (n < s < m), `model.device`, `model.half` (CUDA). Processing FPS and total time are
printed and shown on the dashboard.

**Optional fine-tuning** (GPU strongly recommended):

```bash
python scripts/train.py --model yolov8s.pt --epochs 50 --imgsz 1024 --batch 8
# then copy best.pt to models/ and set model.weights in config.yaml (the shipped default is
# models/visdrone_vehicles_n640.pt, a short CPU fine-tune — see §10)
```

## 7. Methodology

**Detection.** YOLOv8 runs with class filtering inside NMS (`classes=[vehicle ids]`), so non-vehicles
never compete in suppression. Confidence, IoU, input size and device are configurable.

**Tracking.** ByteTrack associates detections to Kalman-predicted tracks in two passes: high-score
detections first, then low-score detections against the leftover tracks. Low scores usually mean
partial occlusion, so this second pass is what keeps IDs alive through it. Unmatched tracks survive
`track_buffer` frames before being dropped. We use Ultralytics' ByteTrack implementation but feed it
our own `Detections`, which keeps detection and tracking separately testable. The buffer is scaled
by the effective frame rate when frame skipping is on.

**Spatial anchor.** The **bottom-center** of each box, `((x1+x2)/2, y2)`, approximates where the
vehicle touches the road. For oblique views the box center would sit above the road surface and
assign tall vehicles to the wrong region.

**Regions.** Defined in normalized coordinates (resolution independent), as an R×C grid or as custom
polygons (normalized or pixel units). Shapely `covers` (not `contains`) is used so points exactly on
an edge, such as the bottom row of the frame, still get a region. Overlaps resolve to the first
region in config order.

**Counting.**
* *Mode 1, unique vehicles:* distinct track IDs. A car crossing R1 → R2 is 1 globally and counts
  once in each of R1 and R2 (so per-region uniques can sum above the global total, by design).
* *Mode 2, region entries:* one event each time a vehicle's region changes into a region;
  leaving and returning adds another. The first confirmed region counts as an entry.
* *Safeguards:* a region change is accepted only after `entry_debounce_frames` consecutive frames
  (stops boundary jitter creating phantom entries); tracks shorter than `min_track_frames` are
  treated as noise and excluded from every count; each track's class is the majority vote over its
  life (smooths car/van flicker).

**Georeferencing.** With ≥4 ground control points (pixel ↔ lon/lat), a planar homography is fitted
by normalized DLT in the local UTM zone (metres, so the fit is isotropic), its reprojection RMSE is
reported, and polygons are transformed pixel → UTM → WGS84 with densified edges. Collinear or
out-of-range GCPs are rejected; high RMSE produces a warning in the output.

## 8. Outputs

For a run with id `<vid>`:

| File | Content |
|---|---|
| `outputs/videos/<vid>_annotated.mp4` | boxes, class, ID, confidence, trajectories, regions, live counts |
| `outputs/tracking/<vid>_tracks.csv` | frame, timestamp_s, track_id, category, confidence, x1..y2, center, bottom-center, region_id |
| `outputs/tracking/<vid>_mot.txt` | MOTChallenge-format tracks (for evaluation) |
| `outputs/reports/<vid>_region_stats.csv` | per-region unique / entries / class counts |
| `outputs/reports/<vid>_entry_events.csv` | track_id, region_id, from_region, frame, timestamp |
| `outputs/reports/<vid>_summary.json` | everything above + timing + config used |
| `outputs/geojson/<vid>_regions.geojson` | one Polygon Feature per region |

**GeoJSON feature properties:** `region_id, region_name, unique_vehicle_count, region_entry_count,
car_count, van_count, truck_count, bus_count, motorcycle_count, tricycle_count, total_detections,
area_fraction_of_frame, video_id, processing_timestamp, coordinate_space` (+ `area_m2`,
`unique_vehicles_per_km2` when georeferenced). `total_detections` counts track-frame observations
inside the region.

**Two coordinate modes, never confused:**

* **Image space (default):** `x = u/width, y = v/height`, origin top-left, y down. Every feature carries
  `"coordinate_space": "image_normalized"` and the collection carries an `"aerialvision"` foreign
  member (RFC 7946 §6.1) explaining this. A GIS viewer will draw it near 0°,0°; that is meaningless.
* **Georeferenced:** true WGS84 (EPSG:4326) lon/lat, only when you provide GCPs. No coordinates are
  ever invented.

Every export is re-read with GeoPandas and checked for closed CCW rings, valid polygons, required
properties and (for WGS84) coordinate ranges before the run is reported as successful.

## 9. Testing and evaluation

```bash
pytest -q                                   # unit + integration tests
python scripts/evaluate.py det --weights models/runs/visdrone_vehicles/weights/best.pt
python scripts/evaluate.py det --weights yolov8n.pt --class-agnostic      # COCO baseline
python scripts/evaluate.py mot --mot-root data/raw/VisDrone2019-MOT-val   # MOTA / IDF1 / IDsw
python scripts/evaluate.py det-vehicle --weights models/visdrone_vehicles_n640.pt --imgsz 960  # vehicle AP, P/R

# No VisDrone-MOT? Build a controlled tracking test from one DET image (synthetic camera pan,
# exact GT; NOT a substitute for VisDrone-MOT), then score it and run the full pipeline on it:
python scripts/make_pan_sequence.py --image data/raw/VisDrone2019-DET-val/images/0000129_02411_d_0000138.jpg
python scripts/evaluate.py mot --mot-root data/samples/pan_mot
python scripts/run_pipeline.py --source data/samples/pan_0000129_02411_d_0000138.mp4 --video-id demo_pan_image
```

The test suite covers: detection output and class filtering (1), tracking ID consistency including
occlusion and new arrivals (2), unique counting (3), region assignment including edges (4), entry
counting (5), movement between regions and re-entry (6), GeoJSON validity in both modes (7),
coordinate transformation against a known perspective homography (8), empty videos and scenes
(9), and invalid input: missing / corrupt / zero-byte / wrong-type files, bad configs, bad
polygons and bad GCPs (10). The end-to-end tests use synthetic video with known ground truth and a
fake detector, so they check the *logic* deterministically.

**Detection metrics:** precision, recall, mAP@0.5 and mAP@0.5:0.95 on VisDrone-DET val, from the
Ultralytics validator. With COCO weights use `--class-agnostic`: class IDs differ, and COCO lacks
van/tricycle, so per-class mAP would be meaningless. In class-agnostic mode *all* COCO predictions,
including people, become "vehicle" predictions, so the number is a pessimistic localisation
baseline, not a vehicle-detector score.

**Tracking metrics** (py-motmetrics, IoU ≥ 0.5, class-agnostic over vehicle classes): MOTA,
IDF1, ID switches, fragmentations, MT/ML, precision and recall. GT is filtered to vehicle
categories and `score=1`; predictions inside VisDrone "ignored region" boxes are discarded first.
This re-implements the protocol in Python; figures can differ slightly from the official MATLAB
toolkit.

## 10. Measured results

All measured on a 2-vCPU Xeon with no GPU. Full tables, protocol and caveats are in
[`docs/TECHNICAL_REPORT.md` §6](docs/TECHNICAL_REPORT.md#6-results).

![Annotated output frame](docs/images/demo_frame.jpg)

| | AP50 | AP50-95 | Recall @0.25 | img/s CPU |
|---|---|---|---|---|
| yolov8n COCO @960 | 0.467 | 0.272 | 0.312 | 8.5 |
| yolov8s COCO @1280 | 0.594 | 0.371 | 0.446 | 1.9 |
| **yolov8n fine-tuned @960** (shipped default) | **0.669** | **0.402** | **0.551** | 8.0 |

*Vehicle-only, class-agnostic, VisDrone2019-DET val (548 images, 23,503 vehicles).*

* **Fine-tune:** 4 epochs on 40 % of VisDrone-DET train, 1.09 h on CPU →
  `models/visdrone_vehicles_n640.pt`.
* **Tracking (synthetic pan over a real VisDrone image, *not* VisDrone-MOT):** MOTA 67.8 %,
  IDF1 80.7 %, 44 ID switches, with fine-tuned weights and `fuse_score: true`. COCO weights:
  MOTA 0 %. VisDrone-MOT itself could not be downloaded in the build environment; run
  `evaluate.py mot` on it yourself.
* **Pipeline:** ~6.9 fps end to end on CPU at 960 px. It counted 147 unique vehicles against
  132 in GT (+11 %, driven by ID switches).
* **Tests:** `pytest` → 73 passed.

## 11. Limitations

* **Detector is the accuracy bottleneck.** COCO weights nearly fail on nadir views. The shipped fine-tune is a small
  CPU run (recall 0.55 at conf 0.25; motorcycles 0.18), so retrain on a GPU for production use.
* **Static camera assumed** for region polygons and the homography. A drifting or panning drone moves
  the scene under fixed regions; per-frame stabilisation/registration is not implemented.
* **Planar ground** assumed for georeferencing; hills and overpasses add error (reported via RMSE).
* **ID switches → over-counting.** Long occlusions (under bridges, behind trees) beyond `track_buffer`
  create a new ID and therefore a second "unique" vehicle. No re-identification model is used.
* **Class flicker** between car and van is smoothed by majority voting but not eliminated.
* **CPU speed.** CPU inference is far below real time at the default 960 px.

## 12. Future work

Full-scale GPU fine-tuning (yolov8s/m, all data, 50+ epochs); SAHI-style tiled inference for tiny objects; video stabilisation plus a
per-frame homography for moving drones; ReID-based association (BoT-SORT/StrongSORT) to cut ID
switches; speed and direction estimation from georeferenced trajectories; origin-destination
matrices between regions; ONNX/TensorRT export; a polygon drawing tool in the dashboard.
