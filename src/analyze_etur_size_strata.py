#!/usr/bin/env python3
"""Descriptive target-size stratification for the unified ETUR frame-level CSV.

Joins accuracy_frame_level.csv to the exact prepared GT manifests and computes
per-size-bin metrics for each method. No inference is run and no labels are
modified. This is a descriptive secondary analysis, not a new test split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--accuracy-csv", required=True)
    p.add_argument("--prepared-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sequences", nargs="*", default=None,
                   help="Optional sequence names; default is every prepared sequence with gt.csv")
    return p.parse_args()


def category(area_fraction: float) -> str:
    # Fixed normalized-area bins, declared before examining method outcomes.
    if area_fraction < 0.001:
        return "tiny"
    if area_fraction < 0.005:
        return "small"
    if area_fraction < 0.020:
        return "medium"
    return "large"


def main():
    a = parse_args()
    csv_path = Path(a.accuracy_csv).expanduser().resolve()
    root = Path(a.prepared_root).expanduser().resolve()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    if not root.is_dir():
        raise FileNotFoundError(root)

    pred = pd.read_csv(csv_path)
    required_pred = {"sequence", "frame_idx", "method", "TP", "FP", "FN", "roi_call"}
    missing = required_pred - set(pred.columns)
    if missing:
        raise ValueError(f"Accuracy CSV missing columns: {sorted(missing)}")
    if pred.duplicated(["sequence", "frame_idx", "method"]).any():
        raise ValueError("Duplicate sequence/frame/method rows in accuracy CSV")

    seq_dirs = (
        [root / s for s in a.sequences]
        if a.sequences
        else sorted(p for p in root.iterdir() if p.is_dir() and (p / "gt.csv").is_file())
    )

    gt_records = []
    image_dim_mismatches = []
    for seq_dir in seq_dirs:
        gt_path = seq_dir / "gt.csv"
        if not gt_path.is_file():
            raise FileNotFoundError(gt_path)
        gt = pd.read_csv(gt_path)
        required_gt = {"frame_idx", "image_path", "exists", "x", "y", "w", "h"}
        missing_gt = required_gt - set(gt.columns)
        if missing_gt:
            raise ValueError(f"{gt_path} missing columns: {sorted(missing_gt)}")
        if gt["frame_idx"].duplicated().any():
            raise ValueError(f"Duplicate frame_idx in {gt_path}")

        for row in gt.itertuples(index=False):
            rel = Path(str(row.image_path))
            if rel.is_absolute() or ".." in rel.parts or str(row.image_path).strip() in ("", "nan"):
                raise ValueError(f"Unsafe image path in {gt_path}: {row.image_path}")
            image_path = seq_dir / rel
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            image = cv2.imread(str(image_path))
            if image is None:
                raise RuntimeError(f"Cannot decode {image_path}")
            img_h, img_w = image.shape[:2]

            exists = int(row.exists)
            if exists not in (0, 1):
                raise ValueError(f"Invalid exists={exists} in {gt_path}, frame {row.frame_idx}")

            if exists:
                x, y, w, h = map(float, (row.x, row.y, row.w, row.h))
                if not np.isfinite([x, y, w, h]).all() or w <= 0 or h <= 0:
                    raise ValueError(f"Invalid GT bbox in {gt_path}, frame {row.frame_idx}")
                if x < 0 or y < 0 or x+w > img_w+1 or y+h > img_h+1:
                    raise ValueError(
                        f"Out-of-bounds GT bbox in {gt_path}, frame {row.frame_idx}: "
                        f"{(x,y,w,h)} vs image {(img_w,img_h)}"
                    )
                area_frac = (w*h)/(img_w*img_h)
                size_cat = category(area_frac)
            else:
                area_frac = np.nan
                size_cat = "absent"

            if hasattr(row, "img_w") and hasattr(row, "img_h"):
                try:
                    if int(row.img_w) != img_w or int(row.img_h) != img_h:
                        image_dim_mismatches.append({
                            "sequence": seq_dir.name,
                            "frame_idx": int(row.frame_idx),
                            "stored_wh": [int(row.img_w), int(row.img_h)],
                            "decoded_wh": [img_w, img_h],
                        })
                except Exception:
                    pass

            gt_records.append({
                "sequence": seq_dir.name,
                "frame_idx": int(row.frame_idx),
                "gt_exists_manifest": exists,
                "gt_area_fraction": area_frac,
                "size_category": size_cat,
                "image_width": img_w,
                "image_height": img_h,
            })

    gt_df = pd.DataFrame(gt_records)
    if gt_df.duplicated(["sequence", "frame_idx"]).any():
        raise ValueError("Duplicate sequence/frame keys in prepared GT manifests")

    merged = pred.merge(gt_df, on=["sequence", "frame_idx"], how="left", validate="many_to_one", indicator=True)
    if (merged["_merge"] != "both").any():
        missing_keys = merged.loc[merged["_merge"] != "both", ["sequence", "frame_idx"]].drop_duplicates()
        raise ValueError(f"Accuracy rows without matching GT rows:\n{missing_keys.head(20)}")
    merged = merged.drop(columns="_merge")

    if "gt_exists" in merged.columns:
        mismatch = merged["gt_exists"].astype(int) != merged["gt_exists_manifest"].astype(int)
        if mismatch.any():
            raise ValueError(f"gt_exists mismatch on {int(mismatch.sum())} accuracy rows")

    expected_methods = sorted(pred["method"].astype(str).unique())
    expected_frames = len(gt_df)
    counts_per_method = pred.groupby("method").size().to_dict()
    if any(v != expected_frames for v in counts_per_method.values()):
        raise ValueError(
            "Each method must have exactly one row per GT frame. "
            f"GT frames={expected_frames}; rows by method={counts_per_method}"
        )

    summary = []
    for (method, size_cat), g in merged.groupby(["method", "size_category"], sort=True):
        tp, fp, fn = (int(g[c].sum()) for c in ("TP", "FP", "FN"))
        n = int(g[["sequence", "frame_idx"]].drop_duplicates().shape[0])
        precision = tp / max(1, tp+fp)
        recall = tp / max(1, tp+fn)
        f1 = 2*precision*recall / max(1e-12, precision+recall)
        summary.append({
            "method": method,
            "size_category": size_cat,
            "frames": n,
            "sequences": int(g["sequence"].nunique()),
            "TP": tp, "FP": fp, "FN": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fp_per_frame": fp/max(1,n),
            "roi_calls": int(g["roi_call"].sum()),
            "roi_call_ratio": float(g["roi_call"].sum())/max(1,n),
        })

    by_seq = []
    for (sequence, size_cat, method), g in merged.groupby(
        ["sequence", "size_category", "method"], sort=True
    ):
        tp, fp, fn = (int(g[c].sum()) for c in ("TP", "FP", "FN"))
        n = int(len(g))
        p = tp/max(1,tp+fp)
        r = tp/max(1,tp+fn)
        by_seq.append({
            "sequence": sequence,
            "size_category": size_cat,
            "method": method,
            "frames": n,
            "TP": tp, "FP": fp, "FN": fn,
            "precision": p, "recall": r,
            "f1": 2*p*r/max(1e-12,p+r),
            "roi_calls": int(g["roi_call"].sum()),
        })

    merged.to_csv(out / "size_stratified_frame_level.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "size_stratified_summary.csv", index=False)
    pd.DataFrame(by_seq).to_csv(out / "size_stratified_by_sequence.csv", index=False)

    audit = {
        "accuracy_csv": str(csv_path),
        "prepared_root": str(root),
        "sequences": sorted(gt_df["sequence"].unique().tolist()),
        "gt_frames": int(len(gt_df)),
        "positive_frames": int((gt_df["gt_exists_manifest"] == 1).sum()),
        "negative_frames": int((gt_df["gt_exists_manifest"] == 0).sum()),
        "methods": expected_methods,
        "rows_per_method": counts_per_method,
        "image_dimension_mismatches": image_dim_mismatches,
        "size_bins": {
            "tiny": "normalized GT area < 0.1% of image area",
            "small": "0.1% <= normalized GT area < 0.5%",
            "medium": "0.5% <= normalized GT area < 2%",
            "large": "normalized GT area >= 2%",
        },
        "interpretation": (
            "Descriptive size-stratified analysis of the existing unified predictions; "
            "not a new independent test set. For MAV-VID all-positive subsets, no "
            "target-absent false-alarm rate can be inferred."
        ),
    }
    (out / "size_stratification_audit.json").write_text(json.dumps(audit, indent=2))

    print("\n=== SIZE-STRATIFIED RESULTS ===")
    print(pd.DataFrame(summary).to_string(index=False))
    print("\nSaved to:", out.resolve())


if __name__ == "__main__":
    main()
