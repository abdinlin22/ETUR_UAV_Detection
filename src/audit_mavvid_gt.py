#!/usr/bin/env python3
"""Audit MAV-VID prepared ground truth and render visual GT contact sheets.

Audits sequences mavvid_1, mavvid_4, and mavvid_8 by default.
It checks:
- gt.csv schema, duplicate/non-monotonic frame indices and frame-index gaps
- image path safety, file existence, image decoding
- exists flag and bbox validity / image-boundary violations
- stored image dimensions vs decoded image dimensions (when present)

It renders GT-only contact sheets for a reproducible sample:
- first/last and temporal quartiles
- fixed-seed random frames
- every frame adjacent to a frame-index discontinuity

This is an audit aid, not an automatic proof that every annotation is correct.
Human visual inspection of the generated sheets remains necessary.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared-root", default="datasets/mavvid_etur/prepared")
    p.add_argument("--sequences", nargs="+", default=["mavvid_1", "mavvid_4", "mavvid_8"])
    p.add_argument("--out-dir", default="outputs/mavvid_gt_audit")
    p.add_argument("--random-samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--panels-per-sheet", type=int, default=12)
    p.add_argument("--panel-width", type=int, default=420)
    return p.parse_args()


def safe_image_path(seq_dir: Path, rel: str) -> Path:
    rp = Path(str(rel))
    if rp.is_absolute() or ".." in rp.parts or str(rel).strip() in ("", "nan", "None"):
        raise ValueError(f"Unsafe or empty image_path: {rel!r}")
    # Keep the lexical relative path. Prepared datasets may intentionally use
    # symlinks to raw-frame storage outside the sequence directory.
    return seq_dir / rp


def get_box(row):
    if int(row["exists"]) == 0:
        return None
    vals = [row.get(k, np.nan) for k in ("x", "y", "w", "h")]
    vals = [float(v) for v in vals]
    if not all(np.isfinite(vals)):
        raise ValueError("non_finite_bbox")
    x, y, w, h = vals
    if w <= 0 or h <= 0:
        raise ValueError("non_positive_bbox_size")
    return (x, y, x + w, y + h)


def choose_samples(df: pd.DataFrame, gap_pairs, n_random: int, seed: int):
    ids = list(df.index)
    chosen = {}

    def add(idx, reason):
        if idx in df.index:
            chosen.setdefault(idx, set()).add(reason)

    if len(df):
        for idx, reason in [
            (df.index[0], "first"),
            (df.index[len(df)//4], "q1"),
            (df.index[len(df)//2], "median"),
            (df.index[(3*len(df))//4], "q3"),
            (df.index[-1], "last"),
        ]:
            add(idx, reason)

    for left_pos, right_pos, left_frame, right_frame in gap_pairs:
        add(left_pos, f"gap_before_{right_frame}")
        add(right_pos, f"gap_after_{left_frame}")

    candidates = [i for i in ids if i not in chosen]
    if candidates and n_random > 0:
        rng = np.random.default_rng(seed)
        take = min(n_random, len(candidates))
        for idx in rng.choice(np.asarray(candidates, dtype=object), size=take, replace=False):
            add(idx, "random_seeded")

    return chosen


def draw_panel(image, row, seq_name, reasons, panel_width):
    h, w = image.shape[:2]
    scale = min(1.0, panel_width / float(w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    canvas = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()

    exists = int(row["exists"])
    label = f"{seq_name} | frame={int(row['frame_idx'])} | {'GT PRESENT' if exists else 'GT ABSENT'}"
    if exists:
        x, y, bw, bh = [float(row[k]) for k in ("x", "y", "w", "h")]
        x1, y1, x2, y2 = [int(round(v * scale)) for v in (x, y, x+bw, y+bh)]
        ch, cw = canvas.shape[:2]
        x1, x2 = max(0, min(cw-1, x1)), max(0, min(cw-1, x2))
        y1, y2 = max(0, min(ch-1, y1)), max(0, min(ch-1, y2))
        if x2 > x1 and y2 > y1:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 220, 40), 2)
    banner_h = 38
    banner = np.full((banner_h, canvas.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(banner, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
    reason_text = ",".join(sorted(reasons))
    footer_h = 28
    footer = np.full((footer_h, canvas.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(footer, reason_text[:75], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (70, 70, 70), 1, cv2.LINE_AA)
    return cv2.vconcat([banner, canvas, footer])


def make_sheets(panels, out_dir: Path, seq_name: str, panels_per_sheet: int):
    if not panels:
        print(f"WARNING: no decodable sampled images for {seq_name}; no contact sheet written")
        return
    for start in range(0, len(panels), panels_per_sheet):
        group = panels[start:start+panels_per_sheet]
        cols = 3
        rows = math.ceil(len(group) / cols)
        cell_w = max(x.shape[1] for x in group)
        cell_h = max(x.shape[0] for x in group)
        padded = []
        for panel in group:
            cell = np.full((cell_h, cell_w, 3), 250, dtype=np.uint8)
            cell[:panel.shape[0], :panel.shape[1]] = panel
            padded.append(cell)
        row_imgs = []
        for r in range(rows):
            row_cells = padded[r*cols:(r+1)*cols]
            while len(row_cells) < cols:
                row_cells.append(np.full((cell_h, cell_w, 3), 250, dtype=np.uint8))
            row_imgs.append(cv2.hconcat(row_cells))
        sheet = cv2.vconcat(row_imgs)
        path = out_dir / f"{seq_name}_gt_contact_{start//panels_per_sheet+1:02d}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError(f"Could not write {path}")
        print("CONTACT_SHEET:", path)


def audit_sequence(seq_dir: Path, args, out_dir: Path, global_rng):
    gt_path = seq_dir / "gt.csv"
    if not gt_path.is_file():
        raise FileNotFoundError(gt_path)

    df = pd.read_csv(gt_path)
    required = {"frame_idx", "image_path", "exists", "x", "y", "w", "h"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"{gt_path} missing columns: {sorted(missing_cols)}")

    original_df = df.copy()
    original_frame_values = pd.to_numeric(original_df["frame_idx"], errors="coerce")
    non_monotonic_original = int((original_frame_values.diff() <= 0).fillna(False).sum())
    invalid_frame_idx = int(original_frame_values.isna().sum())
    if invalid_frame_idx:
        raise ValueError(f"{gt_path} contains {invalid_frame_idx} non-numeric frame_idx values")
    df["frame_idx"] = original_frame_values
    df = df.sort_values("frame_idx", kind="stable").reset_index(drop=True)

    frame_values = pd.to_numeric(df["frame_idx"], errors="coerce")
    duplicate_count = int(frame_values.duplicated().sum())
    diffs = frame_values.diff()
    gap_positions = np.flatnonzero((diffs > 1).fillna(False).to_numpy())
    non_monotonic = non_monotonic_original

    gap_pairs = []
    for pos in gap_positions:
        left_pos, right_pos = int(pos-1), int(pos)
        gap_pairs.append((left_pos, right_pos, int(frame_values.iloc[left_pos]), int(frame_values.iloc[right_pos])))

    samples = choose_samples(df, gap_pairs, args.random_samples, args.seed)
    selected_rows = []
    panels = []

    missing_images = []
    unreadable_images = []
    unsafe_paths = []
    invalid_boxes = []
    out_of_bounds = []
    dimension_mismatch = []
    area_fracs = []
    positives = int((pd.to_numeric(df["exists"], errors="coerce") == 1).sum())
    negatives = int((pd.to_numeric(df["exists"], errors="coerce") == 0).sum())
    invalid_exists = 0

    decoded_cache = {}
    for idx, row in df.iterrows():
        frame_idx = int(row["frame_idx"]) if pd.notna(row["frame_idx"]) else -1
        try:
            exists = int(row["exists"])
            if exists not in (0, 1):
                invalid_exists += 1
                raise ValueError("exists_not_binary")
            box = get_box(row)
        except Exception as e:
            invalid_boxes.append({"sequence": seq_dir.name, "frame_idx": frame_idx, "reason": str(e)})
            box = None

        try:
            image_path = safe_image_path(seq_dir, row["image_path"])
        except Exception as e:
            unsafe_paths.append({"sequence": seq_dir.name, "frame_idx": frame_idx, "reason": str(e)})
            image_path = None

        image = None
        if image_path is not None:
            if not image_path.is_file():
                missing_images.append({"sequence": seq_dir.name, "frame_idx": frame_idx, "path": str(image_path)})
            else:
                image = cv2.imread(str(image_path))
                if image is None:
                    unreadable_images.append({"sequence": seq_dir.name, "frame_idx": frame_idx, "path": str(image_path)})
                else:
                    decoded_cache[idx] = image
                    ih, iw = image.shape[:2]
                    if "img_w" in df.columns and "img_h" in df.columns:
                        try:
                            if int(row["img_w"]) != iw or int(row["img_h"]) != ih:
                                dimension_mismatch.append({
                                    "sequence": seq_dir.name, "frame_idx": frame_idx,
                                    "stored_w": int(row["img_w"]), "stored_h": int(row["img_h"]),
                                    "actual_w": iw, "actual_h": ih
                                })
                        except Exception:
                            pass
                    if box is not None:
                        x1, y1, x2, y2 = box
                        if x1 < 0 or y1 < 0 or x2 > iw or y2 > ih:
                            out_of_bounds.append({
                                "sequence": seq_dir.name, "frame_idx": frame_idx,
                                "bbox_xyxy": [x1, y1, x2, y2], "image_wh": [iw, ih]
                            })
                        area_fracs.append(((x2-x1)*(y2-y1))/(iw*ih))

        if idx in samples:
            reasons = sorted(samples[idx])
            selected_rows.append({
                "sequence": seq_dir.name,
                "frame_idx": frame_idx,
                "image_path": str(image_path) if image_path else str(row["image_path"]),
                "exists": int(row["exists"]) if pd.notna(row["exists"]) else -1,
                "x": row["x"], "y": row["y"], "w": row["w"], "h": row["h"],
                "sample_reasons": "|".join(reasons),
                "image_decoded": image is not None,
            })
            if image is not None:
                panels.append(draw_panel(image, row, seq_dir.name, reasons, args.panel_width))

    summary = {
        "sequence": seq_dir.name,
        "gt_rows": int(len(df)),
        "positive_frames": positives,
        "negative_frames": negatives,
        "invalid_exists_flags": invalid_exists,
        "duplicate_frame_idx": duplicate_count,
        "invalid_frame_idx": invalid_frame_idx,
        "non_monotonic_frame_steps_in_source_csv": non_monotonic,
        "frame_index_gaps": int(len(gap_pairs)),
        "missing_images": len(missing_images),
        "unreadable_images": len(unreadable_images),
        "unsafe_image_paths": len(unsafe_paths),
        "invalid_boxes": len(invalid_boxes),
        "out_of_bounds_boxes": len(out_of_bounds),
        "image_dimension_mismatches": len(dimension_mismatch),
        "sampled_frames": len(selected_rows),
        "bbox_area_fraction_min": min(area_fracs) if area_fracs else np.nan,
        "bbox_area_fraction_median": float(np.median(area_fracs)) if area_fracs else np.nan,
        "bbox_area_fraction_max": max(area_fracs) if area_fracs else np.nan,
    }

    for left_pos, right_pos, left_frame, right_frame in gap_pairs:
        selected_rows.append({
            "sequence": seq_dir.name,
            "frame_idx": None,
            "image_path": None,
            "exists": None,
            "sample_reasons": f"DISCONTINUITY {left_frame}->{right_frame}",
            "image_decoded": None,
        })

    make_sheets(panels, out_dir, seq_dir.name, args.panels_per_sheet)
    return summary, selected_rows, gap_pairs, missing_images, unreadable_images, unsafe_paths, invalid_boxes, out_of_bounds, dimension_mismatch


def main():
    args = parse_args()
    root = Path(args.prepared_root).expanduser().resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise FileNotFoundError(root)

    summaries, selected, gaps, issues = [], [], [], []
    for seq_name in args.sequences:
        seq_dir = root / seq_name
        if not seq_dir.is_dir():
            raise FileNotFoundError(f"Sequence directory missing: {seq_dir}")
        print(f"\n=== Auditing {seq_name} ===")
        result = audit_sequence(seq_dir, args, out_dir, None)
        summary, selected_rows, gap_pairs, *issue_lists = result
        summaries.append(summary)
        selected.extend(selected_rows)
        for left_pos, right_pos, left_frame, right_frame in gap_pairs:
            gaps.append({
                "sequence": seq_name,
                "left_frame_idx": left_frame,
                "right_frame_idx": right_frame,
                "missing_index_count": right_frame-left_frame-1,
            })
        for label, items in zip(
            ["missing_image", "unreadable_image", "unsafe_path", "invalid_box", "out_of_bounds", "dimension_mismatch"],
            issue_lists
        ):
            for item in items:
                issues.append({"issue_type": label, **item})

    pd.DataFrame(summaries).to_csv(out_dir / "gt_audit_summary.csv", index=False)
    pd.DataFrame(selected).to_csv(out_dir / "gt_audit_sampled_frames.csv", index=False)
    pd.DataFrame(gaps).to_csv(out_dir / "gt_audit_discontinuities.csv", index=False)
    pd.DataFrame(issues).to_csv(out_dir / "gt_audit_issues.csv", index=False)

    print("\n=== SUMMARY ===")
    print(pd.DataFrame(summaries).to_string(index=False))
    print("\nSaved:")
    for name in [
        "gt_audit_summary.csv",
        "gt_audit_sampled_frames.csv",
        "gt_audit_discontinuities.csv",
        "gt_audit_issues.csv",
    ]:
        print(out_dir / name)
    print("GT contact sheets are saved in:", out_dir.resolve())
    print("\nNOTE: Visual samples require human review; the script does not certify annotation correctness.")


if __name__ == "__main__":
    main()
