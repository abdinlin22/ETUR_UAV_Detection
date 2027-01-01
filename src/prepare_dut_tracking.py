# src/prepare_dut_tracking.py

import argparse
import csv
import re
import shutil
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare DUT/Anti-UAV tracking sequences into standard frames + gt.csv format."
    )

    parser.add_argument(
        "--raw-root",
        type=str,
        default="datasets/anti_uav_tracking/raw",
        help="Raw tracking dataset root.",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="datasets/anti_uav_tracking/prepared",
        help="Prepared output root.",
    )
    parser.add_argument(
        "--img-root",
        type=str,
        default=None,
        help="Explicit image root, e.g. datasets/anti_uav_tracking/raw/img",
    )
    parser.add_argument(
        "--gt-root",
        type=str,
        default=None,
        help="Explicit GT root, e.g. datasets/anti_uav_tracking/raw/gt",
    )
    parser.add_argument(
        "--bbox-format",
        type=str,
        default="xywh",
        choices=["xywh", "xyxy"],
        help="GT row format. Use xywh for x y w h. Use xyxy for x1 y1 x2 y2.",
    )
    parser.add_argument(
        "--copy-frames",
        action="store_true",
        help="Copy frames into prepared folder. If not set, symlink is attempted, then copy fallback.",
    )
    parser.add_argument(
        "--min-box-size",
        type=float,
        default=1.0,
        help="Minimum valid bbox width/height in pixels.",
    )
    parser.add_argument(
        "--zero-index",
        action="store_true",
        help="Use frame_idx starting from 0. Default starts from 1.",
    )

    return parser.parse_args()


def natural_key(path):
    text = str(path)
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", text)]


def normalize_seq_name(name):
    """
    Examples:
      video01      -> 1
      video01_gt   -> 1
      seq_001      -> 1
      001          -> 1
    """
    stem = Path(name).stem
    nums = re.findall(r"\d+", stem)
    if nums:
        return str(int(nums[-1]))
    return stem.lower()


def auto_find_roots(raw_root):
    raw_root = Path(raw_root)

    img_candidates = [
        raw_root / "img",
        raw_root / "imgs",
        raw_root / "images",
        raw_root / "Image",
        raw_root / "Images",
    ]

    gt_candidates = [
        raw_root / "gt",
        raw_root / "groundtruth",
        raw_root / "ground_truth",
        raw_root / "annotations",
        raw_root / "label",
        raw_root / "labels",
    ]

    img_root = None
    gt_root = None

    for c in img_candidates:
        if c.exists():
            img_root = c
            break

    for c in gt_candidates:
        if c.exists():
            gt_root = c
            break

    if img_root is None:
        img_root = raw_root

    if gt_root is None:
        gt_root = raw_root

    return img_root, gt_root


def find_sequence_dirs(img_root):
    """
    Finds folders that directly contain image files.
    In your case:
      raw/img/video01
      raw/img/video02
      ...
    """
    img_root = Path(img_root)
    seq_dirs = []

    if not img_root.exists():
        raise FileNotFoundError(f"Image root not found: {img_root}")

    for d in img_root.rglob("*"):
        if not d.is_dir():
            continue

        image_files = [
            p for p in d.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]

        if len(image_files) > 0:
            seq_dirs.append(d)

    # Also handle case where img_root itself directly contains frames.
    direct_images = [
        p for p in img_root.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]

    if len(direct_images) > 0:
        seq_dirs.append(img_root)

    seq_dirs = sorted(list(set(seq_dirs)), key=natural_key)
    return seq_dirs


def find_gt_files(gt_root):
    gt_root = Path(gt_root)

    if not gt_root.exists():
        raise FileNotFoundError(f"GT root not found: {gt_root}")

    gt_files = sorted(
        [p for p in gt_root.rglob("*.txt") if p.is_file()],
        key=natural_key,
    )

    return gt_files


def build_gt_map(gt_root):
    """
    Maps normalized sequence key to gt file.

    video01_gt.txt -> key "1"
    video20_gt.txt -> key "20"
    """
    gt_files = find_gt_files(gt_root)
    gt_map = {}

    for gt_path in gt_files:
        key = normalize_seq_name(gt_path.stem)
        gt_map[key] = gt_path

    return gt_map


def parse_gt_line(line):
    """
    Accepts:
      ' 929 559 243 142'
      '929 559 243 142'
      '929,559,243,142'
      '[929, 559, 243, 142]'
    """
    line = line.strip()

    if not line:
        return None

    line = line.replace("[", " ").replace("]", " ")
    line = line.replace("(", " ").replace(")", " ")
    line = line.replace(",", " ")

    parts = [p for p in line.split() if p]

    nums = []
    for p in parts:
        try:
            nums.append(float(p))
        except ValueError:
            continue

    if len(nums) < 4:
        return None

    return nums[:4]


def read_gt_txt(gt_path, bbox_format):
    """
    Reads frame-by-frame gt.

    For xywh:
      x y w h

    For xyxy:
      x1 y1 x2 y2
    """
    rows = []

    lines = gt_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    for line in lines:
        vals = parse_gt_line(line)

        if vals is None:
            rows.append(
                {
                    "exists": 0,
                    "x": None,
                    "y": None,
                    "w": None,
                    "h": None,
                    "x1": None,
                    "y1": None,
                    "x2": None,
                    "y2": None,
                }
            )
            continue

        a, b, c, d = vals

        if bbox_format == "xywh":
            x = a
            y = b
            w = c
            h = d
            x1 = x
            y1 = y
            x2 = x + w
            y2 = y + h
        else:
            x1 = a
            y1 = b
            x2 = c
            y2 = d
            x = x1
            y = y1
            w = x2 - x1
            h = y2 - y1

        rows.append(
            {
                "exists": 1,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )

    return rows


def get_image_size(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    h, w = image.shape[:2]
    return w, h


def validate_and_clamp_box(row, img_w, img_h, min_box_size):
    """
    Converts invalid boxes to exists=0.
    Handles common absent encodings like 0 0 0 0.
    """
    if int(row["exists"]) == 0:
        return row

    x1 = row["x1"]
    y1 = row["y1"]
    x2 = row["x2"]
    y2 = row["y2"]
    w = row["w"]
    h = row["h"]

    if None in [x1, y1, x2, y2, w, h]:
        row["exists"] = 0
        return row

    if w <= min_box_size or h <= min_box_size:
        row["exists"] = 0
        row["x"] = None
        row["y"] = None
        row["w"] = None
        row["h"] = None
        row["x1"] = None
        row["y1"] = None
        row["x2"] = None
        row["y2"] = None
        return row

    if x2 <= x1 or y2 <= y1:
        row["exists"] = 0
        row["x"] = None
        row["y"] = None
        row["w"] = None
        row["h"] = None
        row["x1"] = None
        row["y1"] = None
        row["x2"] = None
        row["y2"] = None
        return row

    # Clamp to image bounds.
    x1 = max(0.0, min(float(img_w - 1), float(x1)))
    y1 = max(0.0, min(float(img_h - 1), float(y1)))
    x2 = max(0.0, min(float(img_w - 1), float(x2)))
    y2 = max(0.0, min(float(img_h - 1), float(y2)))

    w = x2 - x1
    h = y2 - y1

    if w <= min_box_size or h <= min_box_size:
        row["exists"] = 0
        row["x"] = None
        row["y"] = None
        row["w"] = None
        row["h"] = None
        row["x1"] = None
        row["y1"] = None
        row["x2"] = None
        row["y2"] = None
        return row

    row["exists"] = 1
    row["x1"] = x1
    row["y1"] = y1
    row["x2"] = x2
    row["y2"] = y2
    row["x"] = x1
    row["y"] = y1
    row["w"] = w
    row["h"] = h

    return row


def copy_or_link(src, dst, copy_frames):
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists():
        return

    if copy_frames:
        shutil.copy2(src, dst)
        return

    try:
        dst.symlink_to(src.resolve())
    except Exception:
        shutil.copy2(src, dst)


def prepare_sequence(
    seq_dir,
    gt_path,
    out_root,
    bbox_format,
    copy_frames,
    min_box_size,
    zero_index,
):
    image_paths = sorted(
        [
            p for p in seq_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ],
        key=natural_key,
    )

    gt_rows_raw = read_gt_txt(gt_path, bbox_format)

    if len(image_paths) == 0:
        print(f"[WARN] No images found in sequence: {seq_dir}")
        return None

    if len(gt_rows_raw) == 0:
        print(f"[WARN] No GT rows found in: {gt_path}")
        return None

    if len(image_paths) != len(gt_rows_raw):
        print(
            f"[WARN] {seq_dir.name}: image count != gt row count "
            f"({len(image_paths)} images vs {len(gt_rows_raw)} gt rows). "
            f"Using min length."
        )

    n = min(len(image_paths), len(gt_rows_raw))

    out_seq_name = f"seq_{seq_dir.name}"
    out_seq_dir = out_root / out_seq_name
    out_frames_dir = out_seq_dir / "frames"
    out_frames_dir.mkdir(parents=True, exist_ok=True)

    final_rows = []

    for i in range(n):
        img_path = image_paths[i]
        img_size = get_image_size(img_path)

        if img_size is None:
            print(f"[WARN] Could not read image: {img_path}")
            continue

        img_w, img_h = img_size

        row = dict(gt_rows_raw[i])
        row = validate_and_clamp_box(
            row=row,
            img_w=img_w,
            img_h=img_h,
            min_box_size=min_box_size,
        )

        frame_idx = i if zero_index else i + 1
        out_img_name = f"{frame_idx:06d}{img_path.suffix.lower()}"
        out_img_path = out_frames_dir / out_img_name

        copy_or_link(img_path, out_img_path, copy_frames)

        final_rows.append(
            {
                "frame_idx": frame_idx,
                "image_path": f"frames/{out_img_name}",
                "exists": row["exists"],
                "x": row["x"],
                "y": row["y"],
                "w": row["w"],
                "h": row["h"],
                "x1": row["x1"],
                "y1": row["y1"],
                "x2": row["x2"],
                "y2": row["y2"],
                "orig_image_path": str(img_path),
                "orig_gt_path": str(gt_path),
                "img_w": img_w,
                "img_h": img_h,
            }
        )

    gt_csv = out_seq_dir / "gt.csv"

    with gt_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_idx",
                "image_path",
                "exists",
                "x",
                "y",
                "w",
                "h",
                "x1",
                "y1",
                "x2",
                "y2",
                "orig_image_path",
                "orig_gt_path",
                "img_w",
                "img_h",
            ],
        )
        writer.writeheader()
        writer.writerows(final_rows)

    exists_count = sum(1 for r in final_rows if int(r["exists"]) == 1)

    return {
        "sequence": out_seq_name,
        "source_sequence": str(seq_dir),
        "gt_file": str(gt_path),
        "num_frames": len(final_rows),
        "num_gt_exists": exists_count,
        "num_absent": len(final_rows) - exists_count,
        "gt_csv": str(gt_csv),
    }


def main():
    args = parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)

    if args.img_root is not None:
        img_root = Path(args.img_root)
    else:
        img_root, _ = auto_find_roots(raw_root)

    if args.gt_root is not None:
        gt_root = Path(args.gt_root)
    else:
        _, gt_root = auto_find_roots(raw_root)

    print("=" * 80)
    print("Prepare DUT / Anti-UAV Tracking Dataset")
    print("=" * 80)
    print(f"Raw root    : {raw_root}")
    print(f"Image root  : {img_root}")
    print(f"GT root     : {gt_root}")
    print(f"Output root : {out_root}")
    print(f"BBox format : {args.bbox_format}")
    print(f"Copy frames : {args.copy_frames}")
    print("=" * 80)

    seq_dirs = find_sequence_dirs(img_root)
    gt_map = build_gt_map(gt_root)

    print(f"Found sequence dirs: {len(seq_dirs)}")
    print(f"Found GT files     : {len(gt_map)}")

    out_root.mkdir(parents=True, exist_ok=True)

    prepared_summary = []

    for seq_dir in tqdm(seq_dirs, desc="Preparing sequences"):
        seq_key = normalize_seq_name(seq_dir.name)

        if seq_key not in gt_map:
            print(f"[WARN] No GT matched for sequence {seq_dir.name} with key={seq_key}")
            continue

        gt_path = gt_map[seq_key]

        summary = prepare_sequence(
            seq_dir=seq_dir,
            gt_path=gt_path,
            out_root=out_root,
            bbox_format=args.bbox_format,
            copy_frames=args.copy_frames,
            min_box_size=args.min_box_size,
            zero_index=args.zero_index,
        )

        if summary is not None:
            prepared_summary.append(summary)

    summary_df = pd.DataFrame(prepared_summary)
    summary_csv = out_root / "prepared_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n" + "=" * 80)
    print("Prepared Tracking Dataset Summary")
    print("=" * 80)
    print(summary_df)
    print("=" * 80)
    print(f"Saved summary to: {summary_csv}")
    print("=" * 80)


if __name__ == "__main__":
    main()