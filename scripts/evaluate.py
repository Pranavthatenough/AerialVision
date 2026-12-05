"""Evaluate detection (precision / recall / mAP) and tracking (MOTA / IDF1 / ID switches).

DETECTION
    Uses Ultralytics' validator on the vehicle-only VisDrone-DET val split:
        python scripts/evaluate.py det --weights models/runs/visdrone_vehicles/weights/best.pt
    Note: COCO-pretrained weights use different class IDs (car=2, bus=5 ...) and have
    no 'van'/'tricycle', so mAP from a COCO model on this 6-class dataset is not
    meaningful per class. Evaluate COCO weights with --class-agnostic, which collapses
    every vehicle class into one so only localisation quality is measured.

TRACKING
    Runs the full pipeline on VisDrone2019-MOT-val image sequences and compares the
    tracker output with the ground truth using py-motmetrics:
        python scripts/evaluate.py mot --mot-root data/raw/VisDrone2019-MOT-val

    VisDrone-MOT GT line:
        frame, target_id, bbox_left, bbox_top, bbox_w, bbox_h, score, category, truncation, occlusion
    * GT is filtered to the vehicle categories in config (classes.include).
    * category 0 boxes are "ignored regions": predictions whose centre falls inside
      one are discarded before matching (as the official toolkit does).
    * Matching is class-agnostic at IoU >= 0.5.
    This is a faithful re-implementation of the protocol, not the official MATLAB
    toolkit, so numbers may differ slightly from leaderboard figures.

Every number written by this script is measured; nothing is hard-coded.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.detection.class_mapping import VISDRONE_RAW_CLASSES, visdrone_raw_to_category  # noqa: E402

REPORT_DIR = Path("outputs/reports")


# ------------------------------------------------------------------ detection
def eval_detection(a: argparse.Namespace) -> None:
    from ultralytics import YOLO

    from src.detection.detector import resolve_device

    if not Path(a.data).exists():
        sys.exit(f"{a.data} not found. Run scripts/prepare_dataset.py first.")
    model = YOLO(a.weights)
    m = model.val(data=a.data, imgsz=a.imgsz, batch=a.batch, device=resolve_device(a.device),
                  split=a.split, single_cls=a.class_agnostic, plots=True, project="outputs/reports",
                  name="det_eval", exist_ok=True)
    res = {
        "weights": a.weights, "data": a.data, "split": a.split, "imgsz": a.imgsz,
        "class_agnostic": a.class_agnostic,
        "precision": float(m.box.mp), "recall": float(m.box.mr),
        "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
        "per_class_mAP50_95": {model.names[int(c)]: float(v) for c, v in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index])}
        if not a.class_agnostic else None,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "detection_metrics.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"Saved {out}")


# ------------------------------------------------------------------- tracking
def load_mot_gt(path: Path, include: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["frame", "id", "x", "y", "w", "h", "score", "cat", "trunc", "occ"]
    df = pd.read_csv(path, header=None, names=cols)
    ignored = df[df["cat"] == 0]
    df["category"] = df["cat"].map(lambda c: visdrone_raw_to_category(int(c)))
    gt = df[(df["score"] != 0) & df["category"].isin(include)]
    return gt, ignored


def load_pred(path: Path) -> pd.DataFrame:
    cols = ["frame", "id", "x", "y", "w", "h", "conf", "a", "b", "c"]
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path, header=None, names=cols)


def drop_in_ignored(pred: pd.DataFrame, ignored: pd.DataFrame) -> pd.DataFrame:
    if ignored.empty or pred.empty:
        return pred
    keep = np.ones(len(pred), bool)
    ig = ignored.groupby("frame")
    cx = (pred["x"] + pred["w"] / 2).to_numpy()
    cy = (pred["y"] + pred["h"] / 2).to_numpy()
    for i, f in enumerate(pred["frame"].to_numpy()):
        if f in ig.groups:
            r = ig.get_group(f)
            inside = (cx[i] >= r["x"]) & (cx[i] <= r["x"] + r["w"]) & (cy[i] >= r["y"]) & (cy[i] <= r["y"] + r["h"])
            keep[i] = not inside.any()
    return pred[keep]


def eval_tracking(a: argparse.Namespace) -> None:
    import motmetrics as mm

    from src.pipeline import Pipeline

    root = Path(a.mot_root)
    seq_dir, ann_dir = root / "sequences", root / "annotations"
    if not seq_dir.is_dir() or not ann_dir.is_dir():
        sys.exit(f"{root} must contain sequences/ and annotations/ (VisDrone2019-MOT-val layout)")
    cfg = load_config(a.config, {"video": {"write_video": a.save_video, "frame_skip": 1,
                                            "max_frames": a.max_frames},
                                 "model": {"weights": a.weights} if a.weights else {}})
    include = set(cfg["classes"]["include"])
    seqs = sorted(p for p in seq_dir.iterdir() if p.is_dir())
    if a.sequences:
        seqs = [s for s in seqs if s.name in set(a.sequences)]
    if not seqs:
        sys.exit("no sequences selected")
    pipe = Pipeline(cfg)
    out_dir = Path("outputs/eval_mot")
    accs, names, timing = [], [], {}
    for s in seqs:
        print(f"Tracking {s.name} ...")
        res = pipe.run(s, out_dir, video_id=s.name)
        timing[s.name] = {"frames": res.frames_processed, "fps": res.processing_fps}
        gt, ignored = load_mot_gt(ann_dir / f"{s.name}.txt", include)
        if a.max_frames:
            gt = gt[gt["frame"] <= a.max_frames]
        pred = drop_in_ignored(load_pred(Path(res.paths["mot_txt"])), ignored)
        acc = mm.MOTAccumulator(auto_id=False)
        frames = sorted(set(gt["frame"]).union(pred["frame"]))
        gt_g, pr_g = gt.groupby("frame"), pred.groupby("frame")
        for f in frames:
            g = gt_g.get_group(f) if f in gt_g.groups else gt.iloc[0:0]
            p = pr_g.get_group(f) if f in pr_g.groups else pred.iloc[0:0]
            d = _iou_distance(g[["x", "y", "w", "h"]].to_numpy(float), p[["x", "y", "w", "h"]].to_numpy(float))
            acc.update(g["id"].tolist(), p["id"].tolist(), d, frameid=int(f))
        accs.append(acc)
        names.append(s.name)
    mh = mm.metrics.create()
    metrics = ["num_frames", "mota", "motp", "idf1", "idp", "idr", "num_switches", "num_fragmentations",
               "precision", "recall", "num_false_positives", "num_misses", "mostly_tracked", "mostly_lost"]
    summary = mh.compute_many(accs, metrics=metrics, names=names, generate_overall=True)
    print(mm.io.render_summary(summary, formatters=mh.formatters, namemap=mm.io.motchallenge_metric_names))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(REPORT_DIR / "tracking_metrics.csv")
    (REPORT_DIR / "tracking_metrics.json").write_text(json.dumps({
        "weights": cfg["model"]["weights"], "imgsz": cfg["model"]["imgsz"], "classes": sorted(include),
        "iou_threshold": 0.5, "max_frames_per_sequence": a.max_frames, "speed": timing,
        "metrics": json.loads(summary.to_json(orient="index")),
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    print(f"Saved {REPORT_DIR / 'tracking_metrics.csv'}")


# ------------------------------------------------- vehicle-only, class-agnostic
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def _iou_distance(gt_xywh: np.ndarray, pr_xywh: np.ndarray, min_iou: float = 0.5) -> np.ndarray:
    """MOT distance matrix: 1 - IoU, NaN (= cannot match) where IoU < min_iou.
    Replaces motmetrics.distances.iou_matrix, which is broken on NumPy 2."""
    to_xyxy = lambda b: np.column_stack([b[:, :2], b[:, :2] + b[:, 2:4]]) if len(b) else np.zeros((0, 4))  # noqa: E731
    d = 1.0 - _iou(to_xyxy(gt_xywh), to_xyxy(pr_xywh))
    d[d > 1.0 - min_iou] = np.nan
    return d


def _greedy_match(iou: np.ndarray, thr: float) -> tuple[np.ndarray, np.ndarray]:
    """iou: (n_pred sorted by conf desc, n_gt). Returns tp flags per pred and matched gt index (-1)."""
    tp = np.zeros(iou.shape[0], bool)
    gt_of = np.full(iou.shape[0], -1)
    used = np.zeros(iou.shape[1], bool)
    for i in range(iou.shape[0]):
        cand = np.where(~used & (iou[i] >= thr))[0]
        if len(cand):
            j = cand[np.argmax(iou[i, cand])]
            used[j], tp[i], gt_of[i] = True, True, j
    return tp, gt_of


def _ap(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> float:
    """COCO-style 101-point interpolated AP."""
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-conf)
    tpc = np.cumsum(tp[order])
    fpc = np.cumsum(~tp[order])
    rec = tpc / n_gt
    prec = tpc / np.maximum(tpc + fpc, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    pts = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, pts, side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def eval_vehicle_agnostic(a: argparse.Namespace) -> None:
    """Runs the project's VehicleDetector (vehicle classes only) on VisDrone-DET images and
    scores it class-agnostically against vehicle GT. Predictions whose centre lies in an
    'ignored region' or an ignored (score 0) box are discarded, as in the VisDrone protocol."""
    import time

    import cv2

    from src.detection.detector import VehicleDetector

    root = Path(a.det_root)
    img_dir, ann_dir = root / "images", root / "annotations"
    if not img_dir.is_dir():
        sys.exit(f"{img_dir} not found")
    det = VehicleDetector(weights=a.weights, conf=0.001, iou=0.6, imgsz=a.imgsz, device=a.device)
    images = sorted(img_dir.glob("*.jpg"))[: a.limit or None]
    all_conf, all_tp, gt_hits = [], [], []
    gt_cats: list = []
    n_gt = 0
    t0 = time.perf_counter()
    for k, p in enumerate(images, 1):
        img = cv2.imread(str(p))
        raw = np.array([[int(float(v)) for v in l.split(",")[:6]]
                        for l in (ann_dir / f"{p.stem}.txt").read_text().splitlines() if l.strip()]).reshape(-1, 6)
        cats = [visdrone_raw_to_category(c) for c in raw[:, 5]]
        keep = np.array([c is not None for c in cats]) & (raw[:, 4] == 1)
        gt = raw[keep, :4].astype(float)
        gt[:, 2:] += gt[:, :2]
        ign = raw[(raw[:, 5] == 0) | ((raw[:, 4] == 0) & np.array([c is not None for c in cats])), :4].astype(float)
        ign[:, 2:] += ign[:, :2]
        d = det.detect(img)
        boxes, conf = d.xyxy.astype(float), d.conf.astype(float)
        if len(ign) and len(boxes):
            cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
            inside = ((cx[:, None] >= ign[None, :, 0]) & (cx[:, None] <= ign[None, :, 2]) &
                      (cy[:, None] >= ign[None, :, 1]) & (cy[:, None] <= ign[None, :, 3])).any(1)
            boxes, conf = boxes[~inside], conf[~inside]
        order = np.argsort(-conf)
        boxes, conf = boxes[order], conf[order]
        iou = _iou(boxes, gt)
        tps = np.stack([_greedy_match(iou, t)[0] for t in IOU_THRESHOLDS], axis=1) if len(boxes) else np.zeros((0, 10), bool)
        # per-GT recall at IoU 0.5 for predictions at the operating confidence
        op = conf >= a.op_conf
        _, gt_of = _greedy_match(iou[op], 0.5)
        hit = np.zeros(len(gt), bool)
        hit[gt_of[gt_of >= 0]] = True
        gt_hits.append(hit)
        gt_cats += [c for c, kk in zip(cats, keep) if kk]
        all_conf.append(conf)
        all_tp.append(tps)
        n_gt += len(gt)
        if k % 50 == 0:
            print(f"  {k}/{len(images)}")
    dt = time.perf_counter() - t0
    conf = np.concatenate(all_conf)
    tp = np.concatenate(all_tp)
    ap = [_ap(tp[:, i], conf, n_gt) for i in range(10)]
    op = conf >= a.op_conf
    tp_op = int(tp[op, 0].sum())
    hits = np.concatenate(gt_hits)
    per_cat = pd.DataFrame({"cat": gt_cats, "hit": hits}).groupby("cat")["hit"].agg(["count", "mean"])
    res = {
        "protocol": "vehicle-only class-agnostic, VisDrone ignored regions removed",
        "weights": a.weights, "imgsz": a.imgsz, "device": det.device, "images": len(images),
        "gt_vehicles": n_gt,
        "AP50": round(ap[0], 4), "AP50_95": round(float(np.mean(ap)), 4),
        "operating_conf": a.op_conf,
        "precision_at_op": round(tp_op / max(int(op.sum()), 1), 4),
        "recall_at_op": round(tp_op / max(n_gt, 1), 4),
        "recall_at_op_by_gt_class": {c: {"gt": int(r["count"]), "recall": round(float(r["mean"]), 4)}
                                     for c, r in per_cat.iterrows()},
        "seconds": round(dt, 1), "images_per_s": round(len(images) / dt, 2),
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    print(json.dumps(res, indent=2))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / f"detection_vehicle_agnostic_{Path(a.weights).stem}_{a.imgsz}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"Saved {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("det", help="detection mAP / precision / recall")
    d.add_argument("--weights", default="yolov8n.pt")
    d.add_argument("--data", default="data/processed/visdrone_vehicles/data.yaml")
    d.add_argument("--split", default="val")
    d.add_argument("--imgsz", type=int, default=960)
    d.add_argument("--batch", type=int, default=8)
    d.add_argument("--device", default="auto")
    d.add_argument("--class-agnostic", action="store_true")
    t = sub.add_parser("mot", help="tracking MOTA / IDF1 / ID switches")
    t.add_argument("--mot-root", default="data/raw/VisDrone2019-MOT-val")
    t.add_argument("--config", default=None)
    t.add_argument("--weights", default=None)
    t.add_argument("--sequences", nargs="*")
    t.add_argument("--max-frames", type=int, default=None)
    t.add_argument("--save-video", action="store_true")
    v = sub.add_parser("det-vehicle", help="vehicle-only class-agnostic AP using VehicleDetector (works with COCO weights)")
    v.add_argument("--weights", default="models/yolov8n.pt")
    v.add_argument("--det-root", default="data/raw/VisDrone2019-DET-val")
    v.add_argument("--imgsz", type=int, default=960)
    v.add_argument("--device", default="auto")
    v.add_argument("--op-conf", type=float, default=0.25, help="confidence for precision/recall")
    v.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    {"det": eval_detection, "mot": eval_tracking, "det-vehicle": eval_vehicle_agnostic}[a.cmd](a)


if __name__ == "__main__":
    main()
