# AerialVision: Technical Report

*Drone-based vehicle detection, multi-object tracking and geospatial analytics*

## Abstract

AerialVision is a modular pipeline that turns drone video into per-region traffic statistics. YOLOv8
detects motorised vehicles, ByteTrack links detections into persistent tracks, each track's
bottom-center point is assigned to configurable image regions, and two clearly separated metrics
are computed: unique vehicles (one per track ID) and region entry events (re-entries counted).
Results are exported as an annotated video, CSV records and a GeoJSON FeatureCollection in either
labelled image space or true WGS84 coordinates derived from ground control points. This report
describes the design, the decisions behind it, how it was tested, and what was measured.

## 1. Problem definition

Given a video from a (mostly) hovering drone, answer: *how many distinct vehicles of each type
used each part of the scene, and how many times did vehicles enter each part?* Constraints:

1. Every vehicle must be counted once regardless of how many frames it appears in.
2. Region membership must reflect where the vehicle is on the road, not where its box center floats.
3. Spatial output must not imply geographic accuracy it does not have.
4. It must run on a CPU-only laptop, and faster with a GPU.

## 2. Data

**VisDrone2019-DET** (still images, 10 object classes plus "ignored" and "others") is used for the
detector; **VisDrone2019-MOT** (96 sequences with per-object IDs) for tracking evaluation and as
demo footage. Vehicles in VisDrone are small: in the DET val split measured during this build,
the median width of an evaluable vehicle box is reported in §6.1. That size regime is the main reason
COCO-pretrained detectors struggle.

**Class policy.** Application categories are `car, van, truck, bus, motorcycle, tricycle`.
VisDrone `pedestrian`, `people`, `bicycle`, `others` and ignored regions are excluded; `tricycle`
and `awning-tricycle` merge into `tricycle`; `motor` maps to `motorcycle`. Mapping is done by class
*name* through `class_mapping.py`, because the integer IDs of the three label spaces in play (raw
VisDrone 0-11, Ultralytics VisDrone 0-9, COCO 0-79) disagree. Mapping by ID is the classic bug
in projects that switch from COCO to VisDrone weights.

**Preparation.** `scripts/prepare_dataset.py` converts DET annotations to YOLO format, keeping only
evaluable (`score = 1`) vehicle boxes clipped to the image, and writes `data.yaml` with the six
categories in a fixed order.

## 3. System design

### 3.1 Decomposition

| Stage | Module | Input → Output |
|---|---|---|
| Frame source | `pipeline.FrameSource` | video file or image folder → frames, streamed |
| Detection | `detection/detector.py` | BGR frame → `Detections` |
| Tracking | `tracking/tracker.py` | `Detections` → `Tracks` (persistent IDs) |
| History | `tracking/trajectory.py` | `Tracks` → trails, per-track summary, streamed CSV |
| Regions | `spatial/region_manager.py` | point → region id |
| Counting | `spatial/vehicle_counter.py` | (ids, classes, regions) per frame → counts, events |
| Georeferencing | `spatial/georeferencing.py` | pixel → WGS84 |
| Export | `geojson/exporter.py` | regions + counts → validated GeoJSON |
| Visualisation | `visualization/*` | annotated frames, charts |

All interfaces are plain NumPy containers, which is what allows the tests to swap YOLO for a
deterministic fake detector.

### 3.2 Key decisions and trade-offs

**ByteTrack via Ultralytics, called directly.** Options were (a) `model.track()`, (b) the original
ByteTrack repository, (c) Ultralytics' `BYTETracker` class fed our own detections. (a) couples
detection and tracking and hides the per-frame data; (b) adds a heavy dependency with an older
build chain. (c) keeps one dependency and two independently testable stages, so we chose (c).

**Bottom-center anchor.** For oblique drone views the box center of a bus sits well above the road
plane; the bottom edge midpoint is the closest cheap proxy for the ground contact point. It also
matches the point a homography should be applied to, since the homography models the ground plane.

**Debounced region transitions.** Bottom-center points jitter by a few pixels per frame. Without
hysteresis, a car driving along a boundary produced repeated entry events in testing. A change is
accepted only after `entry_debounce_frames` consecutive frames (default 3).

**Noise-track filter.** A false positive that survives one or two frames would otherwise be a
"unique vehicle". Tracks shorter than `min_track_frames` (default 3) are excluded from all counts
but remain in the raw CSV for inspection.

**Majority-vote class.** Per-frame class flicker (car ↔ van is common in VisDrone) is resolved by
voting over the whole track rather than trusting the first or last frame.

**Normalised region definitions.** Regions are stored in [0,1] coordinates so one config serves any
resolution; pixel units are also accepted.

**Georeferencing in UTM, not degrees.** Fitting a homography directly to lon/lat mixes non-isotropic
units (at 47°N a degree of longitude is ~0.68 of a degree of latitude in metres). The fit is done in
the local UTM zone with Hartley-normalised DLT, the RMSE is reported in metres, and transformed
polygon edges are densified before the UTM → WGS84 step.

**Honest image-space GeoJSON.** RFC 7946 removed the `crs` member and assumes WGS84. Rather than
pretend, the exporter writes normalised image coordinates and marks them with an RFC 7946 §6.1
foreign member plus a per-feature `coordinate_space` property.

**Streaming everything.** Frames are read one at a time, tracking history is written to CSV row by
row, and only bounded trails are kept in memory, so memory use does not grow with video length.

**Browser-playable output.** OpenCV writes MPEG-4 Part 2, which browsers do not play; when ffmpeg
is available the video is re-encoded to H.264/yuv420p with `+faststart`.

## 4. Counting semantics

Let a track *t* have a debounced region sequence r₁, r₂, … (consecutive duplicates removed, `None`
meaning outside every region).

* **Global unique count** = |{t : frames(t) ≥ min_track_frames}|.
* **Unique count of region R** = |{t valid : R ∈ {rᵢ}}|. A track visiting R1 then R2 contributes to
  both, so Σ_R unique(R) ≥ global unique.
* **Entries of region R** = Σ_t |{i : rᵢ = R}| for valid t, i.e. every transition into R, including
  the first confirmed region and every re-entry.
* **total_detections of R** = number of (track, frame) observations whose anchor lies in R.

## 5. Verification

The pytest suite (counts in §6.2) is organised by component. Highlights:

* *Counting:* 100 frames of one ID → 1 vehicle; R1→R2 → unique 1 in each and entries [R1, R2];
  R1→R2→R1 → R1 entries 2, unique 1; leaving all regions and returning → second entry; alternating
  R1/R2 jitter → no entry into R2; a 2-frame track → excluded as noise.
* *Tracking:* two vehicles over 30 frames keep exactly one ID each; a 7-frame occlusion keeps the ID;
  a new arrival gets a new ID.
* *Georeferencing:* GCPs generated from a known perspective homography are recovered to < 1 mm
  RMSE and test points to 1e-8°; frame-size rescaling is exact; 3 points, collinear points and
  out-of-range longitudes are rejected; the four 2×2 grid cells' georeferenced areas sum to the
  full-frame area.
* *GeoJSON:* both modes are re-read with GeoPandas; rings are closed and counter-clockwise;
  required properties are present; a non-closed ring is caught by the validator.
* *End to end:* a synthetic video with a car crossing R1→R2, a truck in R3 and a bus appearing
  mid-clip in R4 must produce exactly 3 unique vehicles with the right classes and regions, and
  every output file; frame skipping halves processed frames without changing the count.
* *Robustness:* missing, zero-byte, corrupt and wrong-type inputs, empty image folders, scenes with
  no vehicles, and invalid configs all fail cleanly or return zero counts.

## 6. Results

Everything in this section was measured during the build on a **2-vCPU Intel Xeon @ 2.30 GHz, no GPU**
(PyTorch 2.15, Ultralytics 8.4.215). Raw outputs live in `outputs/reports/` and `docs/training/`.
Nothing here is estimated or copied from elsewhere.

### 6.1 Data statistics (VisDrone2019-DET val)

548 images and 23,503 evaluable vehicle boxes (`score=1`, raw categories 4-10). The median vehicle box
is **31 × 26 px** (10th-90th percentile width: 10-86 px), and **28.4 %** of boxes have a short side
under 16 px. This is why inference size matters so much below.

### 6.2 Tests

`pytest -q` → **73 passed** (≈5 s). The suite covers all ten required areas (README §9).

### 6.3 Detection: vehicle-only, class-agnostic (`scripts/evaluate.py det-vehicle`)

Protocol: all six vehicle categories merged into one "vehicle" class. Only predictions the class map
treats as vehicles are scored, so COCO's `person` boxes are *not* counted as false positives. VisDrone
ignored-region boxes are removed, and IoU matching is greedy. AP is 101-point COCO-style. P and R are
measured at the pipeline's operating confidence of 0.25.

| Weights | imgsz | AP50 | AP50-95 | P @0.25 | R @0.25 | img/s (CPU) |
|---|---|---|---|---|---|---|
| yolov8n COCO | 640 | 0.355 | 0.196 | 0.837 | 0.226 | 15.1 |
| yolov8n COCO | 960 | 0.467 | 0.272 | 0.851 | 0.312 | 8.5 |
| yolov8n COCO | 1280 | 0.523 | 0.313 | 0.839 | 0.369 | 4.7 |
| yolov8s COCO | 960 | 0.540 | 0.332 | 0.860 | 0.389 | 3.4 |
| yolov8s COCO | 1280 | 0.594 | 0.371 | 0.855 | 0.446 | 1.9 |
| **yolov8n fine-tuned (§6.4)** | 640 | 0.572 | 0.327 | 0.807 | 0.455 | 15.2 |
| **yolov8n fine-tuned (§6.4)** | **960** | **0.669** | **0.402** | 0.794 | **0.551** | 8.0 |

Recall at conf 0.25, broken down by ground-truth class:

| Weights @ imgsz | car | van | bus | truck | tricycle | motorcycle |
|---|---|---|---|---|---|---|
| yolov8n COCO @960 | 0.419 | 0.341 | 0.343 | 0.233 | 0.168 | 0.049 |
| yolov8s COCO @1280 | 0.572 | 0.514 | 0.558 | 0.425 | 0.281 | 0.107 |
| yolov8n fine-tuned @960 | **0.706** | **0.641** | 0.510 | 0.409 | **0.299** | **0.176** |

What the numbers show:
* **Inference size dominates for COCO weights.** yolov8n goes from AP50 0.355 to 0.523 between
  640 and 1280 px, which fits the 31-px median object.
* **A short fine-tune beats a 3× larger model.** The fine-tuned yolov8n at 960 px outperforms
  COCO yolov8s at 1280 px (AP50 0.669 vs 0.594) while running ~4× faster on CPU.
* **Motorcycles are the weak class** (recall ≤ 0.18). They are tiny, and VisDrone labels many that
  are ridden, which look like people from above.
* **Nadir views break COCO weights.** On the straight-down scene used in §6.5, frame 1 at
  conf ≥ 0.25 gave 0 detections for COCO yolov8n@960 (max conf 0.081), 4 for yolov8n@1280,
  0 for yolov8s@960 and 1 for yolov8s@1280. COCO has almost no top-down cars.

### 6.4 Fine-tuning run (CPU)

`scripts/train.py --model yolov8n.pt --epochs 4 --imgsz 640 --batch 8 --fraction 0.4 --close-mosaic 1 --no-val`:
**40 % of VisDrone-DET train (≈2,590 images), 4 epochs, 1.09 h on 2 CPU cores.** The result is shipped
as `models/visdrone_vehicles_n640.pt` (6.5 MB) and is the default in `config.yaml`.

Ultralytics validation after the final epoch (class-aware, imgsz 640, val split; `docs/training/results.csv`):

| class | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | 0.415 | 0.300 | 0.276 | 0.160 |
| car | 0.490 | 0.678 | 0.620 | 0.385 |
| van | 0.253 | 0.271 | 0.196 | 0.127 |
| truck | 0.442 | 0.165 | 0.180 | 0.109 |
| bus | 0.457 | 0.299 | 0.289 | 0.188 |
| motorcycle | 0.463 | 0.221 | 0.212 | 0.073 |
| tricycle | 0.383 | 0.167 | 0.157 | 0.079 |

This is a deliberately small budget. Losses were still falling at epoch 4 (box 1.74→1.54,
cls 1.84→1.26), so a full GPU run (`--fraction 1.0 --epochs 50 --imgsz 1024`, yolov8s/m) should
improve substantially. The van/truck scores show that class confusion, not localisation, is the
main remaining error for the larger vehicles.

### 6.5 Tracking

**VisDrone-MOT could not be evaluated in this build environment** (the dataset's Google Drive and
aiskyeye mirrors were unreachable). `scripts/evaluate.py mot` is ready for it; see README §9.

As a controlled stand-in, `scripts/make_pan_sequence.py` slides a 1280×720 window across one real
VisDrone-DET val image (`0000129_02411_d_0000138`, 1920×1080, nadir view) for 90 frames, so every
annotated vehicle has an exact GT track (132 vehicles: 90 car, 19 van, 7 truck, 1 tricycle,
15 motorcycle). **This is synthetic camera motion over static vehicles. It has no real object motion,
occlusion or blur and is not a substitute for VisDrone-MOT.** It still exercises real detections and
ByteTrack association under apparent motion of ~9 px/frame.

| Weights | fuse_score | MOTA | IDF1 | IDsw | FM | Prcn | Rcll | FP | FN | MT / ML |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8n COCO @960 | true | 0.0 % | 0.0 % | 0 | – | – | 0.0 % | – | 8,193 | – |
| yolov8n COCO @960 | false | 1.1 % | 2.2 % | 7 | – | – | 1.2 % | – | – | – |
| **fine-tuned @960** | **true** | **67.8 %** | **80.7 %** | **44** | 45 | 91.2 % | 75.6 % | 594 | 2,003 | 86 / 22 |
| fine-tuned @960 | false | 62.2 % | 78.2 % | 68 | 90 | 85.5 % | 75.9 % | 1,053 | 1,974 | 84 / 20 |

`fuse_score: true` (the default) is better with the fine-tuned detector: fewer ID switches and
44 % fewer false positives. With COCO weights the low confidences make fusing harmful, but those
weights fail on this view anyway.

### 6.6 End-to-end pipeline and counting

`scripts/run_pipeline.py` on the 90-frame pan video (fine-tuned weights, 960 px, 2×2 grid), run with
`video_id` values `demo_pan_image` and `demo_pan_georef`:

* **Speed:** 6.8-6.9 processed fps on CPU end to end (detection, tracking, regions, annotation,
  video writing). The whole run took 16.5 s, including model load and H.264 re-encode.
* **Counts:** 147 unique vehicles versus 132 in GT (**+11 %**). 184 raw track IDs, of which 37 were
  removed by the `min_track_frames: 3` noise filter. The remaining over-count matches the 44 ID
  switches in §6.5: every switch creates a phantom "unique" vehicle. Class split: 112 car, 31 van,
  1 truck, 1 tricycle, 2 motorcycle (GT: 90/19/7/1/15). The detector under-recognises trucks and
  motorcycles and tends to label trucks as van.
* **Entry events:** 241 across 4 regions. Because the camera pans, vehicles legitimately cross fixed
  image regions here.
* **GeoJSON:** both runs validated (4 features, closed CCW rings). The georeferenced run used the
  **synthetic** `configs/gcp_example.yaml` (an exact rectangle, so RMSE is 0.00 m by construction).
  Its coordinates show the format only and are not the scene's real location.

A frame from the annotated output is at `docs/images/demo_frame.jpg`. The dashboard loads these
results with no errors (Streamlit AppTest: 0 exceptions, all 5 tabs rendered).

## 7. Discussion

The pipeline's *logic* (counting, region transitions, georeferencing, export) is verified against
known ground truth. Its *accuracy on real footage* is bounded by the detector, and §6 makes this
concrete. COCO weights are a weak baseline for top-down vehicles around 31 px wide, and they fail
almost completely on nadir views. One hour of CPU fine-tuning on 40 % of VisDrone-DET raised
vehicle AP50 from 0.467 to 0.669 at the same 960 px and speed, and took the nadir tracking test
from MOTA 0 % to 67.8 %. More training (GPU, full data, larger model) is the clearest next gain,
followed by tiled (SAHI-style) inference for the smallest objects.

Unique counts are only as good as identity preservation. In §6.6 the +11 % over-count tracks the
44 ID switches almost one-for-one. IDF1 and ID switches on VisDrone-MOT are therefore the metrics
to watch when tuning `track_buffer` and the association thresholds. A ReID-capable tracker is the
structural fix.

## 8. Limitations and future work

See README §11-12: static-camera and flat-ground assumptions, no ReID, CPU speed, and the planned
extensions (stabilisation with per-frame homographies, ReID trackers, speed estimation, OD matrices,
ONNX/TensorRT export).

## 9. Reproducibility

Every run writes `outputs/reports/<video_id>_summary.json` containing the full configuration,
software device, frame counts, timing and GeoJSON validation result. Evaluation scripts write
`outputs/reports/detection_metrics.json` and `outputs/reports/tracking_metrics.{csv,json}` with
timestamps and the weights used.
