import argparse
import os
import glob
from pathlib import Path
from typing import Optional, List, Tuple, Dict

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


Box = Optional[List[float]]


# ============================================================
# Basic utilities
# ============================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def valid_box(box: Box) -> bool:
    if box is None:
        return False
    x1, y1, x2, y2 = box
    return x2 > x1 and y2 > y1


def xywh_to_xyxy(x, y, w, h) -> List[float]:
    return [float(x), float(y), float(x) + float(w), float(y) + float(h)]


def box_area(box: Box) -> float:
    if not valid_box(box):
        return 0.0
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_iou(a: Box, b: Box) -> float:
    if not valid_box(a) or not valid_box(b):
        return 0.0

    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    union = box_area(a) + box_area(b) - inter
    if union <= 0:
        return 0.0

    return inter / union


def normalize_sequence_name(seq_name: str) -> str:
    seq_name = str(seq_name)
    if seq_name.startswith("seq_"):
        seq_name = seq_name.replace("seq_", "", 1)
    return seq_name


def size_category_from_gt(gt_box: Box, img_w: int, img_h: int) -> str:
    if not valid_box(gt_box):
        return "absent"

    area_norm = box_area(gt_box) / max(1.0, float(img_w * img_h))

    if area_norm < 0.001:
        return "tiny"
    if area_norm < 0.005:
        return "small"
    if area_norm < 0.020:
        return "medium"
    return "large"


# ============================================================
# Dataset loading
# ============================================================

def list_sequences(prepared_root: Path) -> List[Path]:
    seq_dirs = sorted([p for p in prepared_root.iterdir() if p.is_dir()])
    seq_dirs = [p for p in seq_dirs if (p / "gt.csv").exists()]
    return seq_dirs


def read_gt_csv(gt_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(gt_csv)

    required = {"frame_idx", "exists"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {gt_csv}: {missing}")

    return df


def get_gt_box_from_row(row) -> Box:
    exists = int(row["exists"])
    if exists == 0:
        return None

    if all(c in row.index for c in ["x", "y", "w", "h"]):
        return xywh_to_xyxy(row["x"], row["y"], row["w"], row["h"])

    if all(c in row.index for c in ["gt_x", "gt_y", "gt_w", "gt_h"]):
        return xywh_to_xyxy(row["gt_x"], row["gt_y"], row["gt_w"], row["gt_h"])

    if all(c in row.index for c in ["x1", "y1", "x2", "y2"]):
        return [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]

    if all(c in row.index for c in ["gt_x1", "gt_y1", "gt_x2", "gt_y2"]):
        return [float(row["gt_x1"]), float(row["gt_y1"]), float(row["gt_x2"]), float(row["gt_y2"])]

    return None


def resolve_image_size(row, image) -> Tuple[int, int]:
    h, w = image.shape[:2]

    if "img_w" in row.index and "img_h" in row.index:
        try:
            return int(row["img_w"]), int(row["img_h"])
        except Exception:
            return w, h

    return w, h


def find_image_file(seq_img_dir: Path, frame_idx: int) -> Optional[Path]:
    if not seq_img_dir.exists():
        return None

    candidates = []
    for ext in ["png", "jpg", "jpeg", "bmp"]:
        candidates.extend([
            seq_img_dir / f"{frame_idx}.{ext}",
            seq_img_dir / f"{frame_idx:03d}.{ext}",
            seq_img_dir / f"{frame_idx:04d}.{ext}",
            seq_img_dir / f"{frame_idx:05d}.{ext}",
            seq_img_dir / f"{frame_idx:06d}.{ext}",
        ])

    for p in candidates:
        if p.exists():
            return p

    images = []
    for ext in ["png", "jpg", "jpeg", "bmp"]:
        images.extend(glob.glob(str(seq_img_dir / f"*.{ext}")))

    images = sorted(images)

    for img_path in images:
        stem = Path(img_path).stem
        try:
            if int(stem) == int(frame_idx):
                return Path(img_path)
        except Exception:
            pass

    idx0 = int(frame_idx)
    idx1 = int(frame_idx) - 1

    if 0 <= idx0 < len(images):
        return Path(images[idx0])
    if 0 <= idx1 < len(images):
        return Path(images[idx1])

    return None


# ============================================================
# YOLO / tracker inference
# ============================================================

def yolo_best_box(model, image, imgsz: int, conf: float, device: str):
    results = model.predict(
        source=image,
        imgsz=imgsz,
        conf=conf,
        device=device,
        verbose=False
    )

    if len(results) == 0:
        return None, 0.0, None

    r = results[0]

    if r.boxes is None or len(r.boxes) == 0:
        return None, 0.0, None

    boxes = r.boxes.xyxy.detach().cpu().numpy()
    confs = r.boxes.conf.detach().cpu().numpy()

    if len(boxes) == 0:
        return None, 0.0, None

    best_idx = int(np.argmax(confs))
    best_box = boxes[best_idx].astype(float).tolist()
    best_conf = float(confs[best_idx])

    return best_box, best_conf, None


def tracker_best_box(
    model,
    image,
    imgsz: int,
    conf: float,
    device: str,
    tracker_yaml: str,
):
    """
    Uses Ultralytics built-in trackers:
    - bytetrack.yaml
    - botsort.yaml

    We run frame-by-frame with persist=True.
    For single-UAV evaluation, we select the highest-confidence tracked box.
    """
    results = model.track(
        source=image,
        imgsz=imgsz,
        conf=conf,
        device=device,
        tracker=tracker_yaml,
        persist=True,
        verbose=False
    )

    if len(results) == 0:
        return None, 0.0, None

    r = results[0]

    if r.boxes is None or len(r.boxes) == 0:
        return None, 0.0, None

    boxes = r.boxes.xyxy.detach().cpu().numpy()

    if hasattr(r.boxes, "conf") and r.boxes.conf is not None:
        confs = r.boxes.conf.detach().cpu().numpy()
    else:
        confs = np.ones(len(boxes), dtype=np.float32)

    if hasattr(r.boxes, "id") and r.boxes.id is not None:
        ids = r.boxes.id.detach().cpu().numpy()
    else:
        ids = np.array([-1] * len(boxes))

    if len(boxes) == 0:
        return None, 0.0, None

    best_idx = int(np.argmax(confs))
    best_box = boxes[best_idx].astype(float).tolist()
    best_conf = float(confs[best_idx])
    best_id = int(ids[best_idx]) if len(ids) > best_idx else None

    return best_box, best_conf, best_id


# ============================================================
# Evaluation
# ============================================================

def eval_prediction(pred_box: Box, gt_box: Box, gt_exists: bool, iou_thr: float):
    pred_exists = valid_box(pred_box)
    iou = box_iou(pred_box, gt_box) if pred_exists and gt_exists else 0.0

    tp = int(gt_exists and pred_exists and iou >= iou_thr)
    fn = int(gt_exists and (not pred_exists or iou < iou_thr))
    fp = int(pred_exists and ((not gt_exists) or (gt_exists and iou < iou_thr)))
    tn = int((not gt_exists) and (not pred_exists))

    return tp, fp, fn, tn, iou


def summarize_frame_results(df: pd.DataFrame, conf: float, iou_thr: float):
    rows = []

    for method, g in df.groupby("method"):
        tp = int(g["TP"].sum())
        fp = int(g["FP"].sum())
        fn = int(g["FN"].sum())
        tn = int(g["TN"].sum())
        frames = len(g)

        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        fp_per_frame = fp / max(1, frames)
        miss_rate = fn / max(1, tp + fn)
        mean_iou_tp = float(g.loc[g["TP"] == 1, "iou"].mean()) if (g["TP"] == 1).any() else 0.0

        rows.append({
            "method": method,
            "frames": frames,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fp_per_frame": fp_per_frame,
            "miss_rate": miss_rate,
            "conf_threshold": conf,
            "iou_threshold": iou_thr,
            "mean_iou_tp": mean_iou_tp,
        })

    out = pd.DataFrame(rows)

    order = {
        "yolo_only": 0,
        "bytetrack": 1,
        "botsort": 2,
    }

    if len(out) > 0:
        out["rank"] = out["method"].map(order).fillna(99)
        out = out.sort_values("rank").drop(columns=["rank"])

    return out


def summarize_by_size(df: pd.DataFrame):
    rows = []
    valid = df[df["size_category"] != "absent"].copy()

    for (method, size), g in valid.groupby(["method", "size_category"]):
        tp = int(g["TP"].sum())
        fp = int(g["FP"].sum())
        fn = int(g["FN"].sum())
        tn = int(g["TN"].sum())
        frames = len(g)

        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        fp_per_frame = fp / max(1, frames)

        rows.append({
            "method": method,
            "size_category": size,
            "frames": frames,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fp_per_frame": fp_per_frame,
        })

    out = pd.DataFrame(rows)

    method_order = {
        "yolo_only": 0,
        "bytetrack": 1,
        "botsort": 2,
    }

    size_order = {
        "tiny": 0,
        "small": 1,
        "medium": 2,
        "large": 3,
    }

    if len(out) > 0:
        out["method_rank"] = out["method"].map(method_order).fillna(99)
        out["size_rank"] = out["size_category"].map(size_order).fillna(99)
        out = out.sort_values(["size_rank", "method_rank"]).drop(columns=["method_rank", "size_rank"])

    return out


# ============================================================
# Main runner
# ============================================================

def reset_tracker_if_possible(model):
    """
    Ultralytics tracker state is internally managed.
    Creating separate YOLO objects per tracker method is the cleanest reset.
    This function is kept for compatibility; the script uses separate models.
    """
    return


def run(args):
    prepared_root = Path(args.prepared_root)
    raw_root = Path(args.raw_root)
    out_dir = Path(args.out_dir)
    ensure_dir(str(out_dir))

    print("=" * 80)
    print("Strong Tracking Baselines: YOLO-only / ByteTrack / BoT-SORT")
    print("=" * 80)
    print(f"Model        : {args.model}")
    print(f"Prepared root: {prepared_root}")
    print(f"Raw root     : {raw_root}")
    print(f"Output dir   : {out_dir}")
    print(f"imgsz        : {args.imgsz}")
    print(f"conf         : {args.conf}")
    print(f"device       : {args.device}")
    print("=" * 80)

    # Separate model objects help avoid tracker-state interference.
    yolo_model = YOLO(args.model)
    byte_model = YOLO(args.model)
    botsort_model = YOLO(args.model)

    seq_dirs = list_sequences(prepared_root)

    if args.max_sequences is not None and args.max_sequences > 0:
        seq_dirs = seq_dirs[:args.max_sequences]

    print(f"Sequences: {len(seq_dirs)}")

    frame_rows = []

    for seq_i, seq_dir in enumerate(seq_dirs):
        sequence = seq_dir.name
        raw_sequence = normalize_sequence_name(sequence)

        gt_csv = seq_dir / "gt.csv"
        gt_df = read_gt_csv(gt_csv)

        seq_img_dir = raw_root / raw_sequence

        if not seq_img_dir.exists():
            seq_img_dir = raw_root / sequence

        print(f"[{seq_i + 1}/{len(seq_dirs)}] {sequence} -> images: {seq_img_dir}")

        # Reset tracker state per sequence by recreating tracker models.
        # This is slower but cleaner and avoids ID carryover across videos.
        byte_model = YOLO(args.model)
        botsort_model = YOLO(args.model)

        for _, gt_row in gt_df.iterrows():
            frame_idx = int(gt_row["frame_idx"])
            img_path = find_image_file(seq_img_dir, frame_idx)

            if img_path is None:
                print(f"[WARN] Image not found: sequence={sequence}, frame={frame_idx}")
                continue

            image = cv2.imread(str(img_path))
            if image is None:
                print(f"[WARN] Failed to read image: {img_path}")
                continue

            img_w, img_h = resolve_image_size(gt_row, image)

            gt_exists = int(gt_row["exists"]) == 1
            gt_box = get_gt_box_from_row(gt_row)
            size_cat = size_category_from_gt(gt_box, img_w, img_h)

            outputs = {}

            yolo_box, yolo_conf, _ = yolo_best_box(
                model=yolo_model,
                image=image,
                imgsz=args.imgsz,
                conf=args.conf,
                device=args.device,
            )
            outputs["yolo_only"] = {
                "box": yolo_box,
                "conf": yolo_conf,
                "track_id": None,
            }

            byte_box, byte_conf, byte_id = tracker_best_box(
                model=byte_model,
                image=image,
                imgsz=args.imgsz,
                conf=args.conf,
                device=args.device,
                tracker_yaml=args.bytetrack_yaml,
            )
            outputs["bytetrack"] = {
                "box": byte_box,
                "conf": byte_conf,
                "track_id": byte_id,
            }

            botsort_box, botsort_conf, botsort_id = tracker_best_box(
                model=botsort_model,
                image=image,
                imgsz=args.imgsz,
                conf=args.conf,
                device=args.device,
                tracker_yaml=args.botsort_yaml,
            )
            outputs["botsort"] = {
                "box": botsort_box,
                "conf": botsort_conf,
                "track_id": botsort_id,
            }

            for method_name, out in outputs.items():
                pred_box = out["box"]
                conf = out["conf"]
                track_id = out["track_id"]

                tp, fp, fn, tn, iou = eval_prediction(
                    pred_box=pred_box,
                    gt_box=gt_box,
                    gt_exists=gt_exists,
                    iou_thr=args.iou,
                )

                gt_x1 = gt_y1 = gt_x2 = gt_y2 = np.nan
                if valid_box(gt_box):
                    gt_x1, gt_y1, gt_x2, gt_y2 = gt_box

                pred_x1 = pred_y1 = pred_x2 = pred_y2 = np.nan
                if valid_box(pred_box):
                    pred_x1, pred_y1, pred_x2, pred_y2 = pred_box

                frame_rows.append({
                    "sequence": sequence,
                    "frame_idx": frame_idx,
                    "image_path": str(img_path),
                    "method": method_name,
                    "gt_exists": int(gt_exists),
                    "gt_x1": gt_x1,
                    "gt_y1": gt_y1,
                    "gt_x2": gt_x2,
                    "gt_y2": gt_y2,
                    "pred_exists": int(valid_box(pred_box)),
                    "pred_x1": pred_x1,
                    "pred_y1": pred_y1,
                    "pred_x2": pred_x2,
                    "pred_y2": pred_y2,
                    "pred_conf": conf,
                    "track_id": track_id,
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "TN": tn,
                    "iou": iou,
                    "size_category": size_cat,
                })

    frame_df = pd.DataFrame(frame_rows)

    frame_csv = out_dir / "tracking_baseline_frame_level.csv"
    summary_csv = out_dir / "tracking_baseline_summary.csv"
    size_csv = out_dir / "tracking_baseline_by_size.csv"

    frame_df.to_csv(frame_csv, index=False)

    summary_df = summarize_frame_results(
        df=frame_df,
        conf=args.conf,
        iou_thr=args.iou,
    )
    summary_df.to_csv(summary_csv, index=False)

    size_df = summarize_by_size(frame_df)
    size_df.to_csv(size_csv, index=False)

    print("=" * 80)
    print("Saved outputs")
    print("=" * 80)
    print(f"Frame CSV  : {frame_csv}")
    print(f"Summary CSV: {summary_csv}")
    print(f"Size CSV   : {size_csv}")
    print("=" * 80)

    print("\nMain summary:")
    print(summary_df)

    print("\nSize summary:")
    print(size_df)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run strong tracking-by-detection baselines for Anti-UAV tracking."
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to YOLO weights, e.g. best.pt"
    )
    parser.add_argument(
        "--prepared-root",
        type=str,
        default="datasets/anti_uav_tracking/prepared",
        help="Prepared tracking root containing seq_videoXX/gt.csv"
    )
    parser.add_argument(
        "--raw-root",
        type=str,
        default="datasets/anti_uav_tracking/raw/img",
        help="Raw image root containing videoXX folders"
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/strong_tracking_baselines",
        help="Output directory"
    )

    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)

    parser.add_argument(
        "--bytetrack-yaml",
        type=str,
        default="bytetrack.yaml",
        help="Ultralytics ByteTrack config"
    )
    parser.add_argument(
        "--botsort-yaml",
        type=str,
        default="botsort.yaml",
        help="Ultralytics BoT-SORT config"
    )

    parser.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Debug: run only first N sequences"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)