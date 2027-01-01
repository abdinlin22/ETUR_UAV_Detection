import argparse
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert DUT Anti-UAV XML annotations to YOLO format."
    )

    parser.add_argument(
        "--raw-root",
        type=str,
        default="datasets/anti_uav/raw",
        help="Raw DUT Anti-UAV root containing train/val/test folders.",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="datasets/anti_uav_yolo",
        help="Output YOLO-format dataset root.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Dataset splits to convert.",
    )
    parser.add_argument(
        "--class-id",
        type=int,
        default=0,
        help="Class id for UAV.",
    )
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy images to YOLO folder. Recommended on Linux/HPC.",
    )
    parser.add_argument(
        "--empty-label-for-missing",
        action="store_true",
        help="Create empty label file if annotation is missing.",
    )
    parser.add_argument(
        "--skip-difficult",
        action="store_true",
        help="Skip objects marked difficult=1 in Pascal VOC XML.",
    )

    return parser.parse_args()


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def find_images(split_dir: Path):
    images = []
    for p in split_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            images.append(p)
    return sorted(images)


def find_xml_for_image(split_dir: Path, image_path: Path):
    stem = image_path.stem

    candidate_dirs = [
        image_path.parent,
        split_dir / "Annotations",
        split_dir / "annotations",
        split_dir / "Annotation",
        split_dir / "annotation",
        split_dir / "labels",
        split_dir / "Labels",
    ]

    for d in candidate_dirs:
        xml_path = d / f"{stem}.xml"
        if xml_path.exists():
            return xml_path

    for p in split_dir.rglob(f"{stem}.xml"):
        if p.is_file():
            return p

    return None


def get_xml_image_size(root):
    size = root.find("size")
    if size is None:
        return None

    width_node = size.find("width")
    height_node = size.find("height")

    if width_node is None or height_node is None:
        return None

    try:
        w = int(float(width_node.text))
        h = int(float(height_node.text))
        return w, h
    except Exception:
        return None


def read_image_size(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    h, w = image.shape[:2]
    return w, h


def safe_float(node):
    if node is None or node.text is None:
        return None
    try:
        return float(node.text)
    except Exception:
        return None


def parse_xml_to_yolo_lines(xml_path: Path, img_w: int, img_h: int, class_id: int, skip_difficult: bool):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    lines = []

    for obj in root.findall("object"):
        difficult_node = obj.find("difficult")
        if skip_difficult and difficult_node is not None:
            try:
                if int(difficult_node.text) == 1:
                    continue
            except Exception:
                pass

        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        xmin = safe_float(bndbox.find("xmin"))
        ymin = safe_float(bndbox.find("ymin"))
        xmax = safe_float(bndbox.find("xmax"))
        ymax = safe_float(bndbox.find("ymax"))

        if None in [xmin, ymin, xmax, ymax]:
            continue

        xmin = max(0.0, min(float(img_w - 1), xmin))
        ymin = max(0.0, min(float(img_h - 1), ymin))
        xmax = max(0.0, min(float(img_w - 1), xmax))
        ymax = max(0.0, min(float(img_h - 1), ymax))

        box_w = xmax - xmin
        box_h = ymax - ymin

        if box_w <= 1 or box_h <= 1:
            continue

        x_center = (xmin + box_w / 2.0) / img_w
        y_center = (ymin + box_h / 2.0) / img_h
        norm_w = box_w / img_w
        norm_h = box_h / img_h

        x_center = min(max(x_center, 0.0), 1.0)
        y_center = min(max(y_center, 0.0), 1.0)
        norm_w = min(max(norm_w, 0.0), 1.0)
        norm_h = min(max(norm_h, 0.0), 1.0)

        lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}"
        )

    return lines


def copy_or_symlink_image(src: Path, dst: Path, copy_images: bool):
    ensure_dir(dst.parent)

    if dst.exists():
        return

    if copy_images:
        shutil.copy2(src, dst)
    else:
        try:
            os.symlink(src.resolve(), dst)
        except Exception:
            shutil.copy2(src, dst)


def convert_split(
    raw_root: Path,
    out_root: Path,
    split: str,
    class_id: int,
    copy_images: bool,
    empty_label_for_missing: bool,
    skip_difficult: bool,
):
    split_dir = raw_root / split

    out_img_dir = out_root / split / "images"
    out_lbl_dir = out_root / split / "labels"

    ensure_dir(out_img_dir)
    ensure_dir(out_lbl_dir)

    if not split_dir.exists():
        print(f"[WARN] Split directory does not exist: {split_dir}")
        return {
            "split": split,
            "images_found": 0,
            "images_converted": 0,
            "xml_found": 0,
            "labels_written": 0,
            "boxes_written": 0,
            "missing_xml": 0,
        }

    images = find_images(split_dir)

    images_converted = 0
    xml_found = 0
    labels_written = 0
    boxes_written = 0
    missing_xml = 0

    print(f"\n[INFO] Split: {split}")
    print(f"[INFO] Split dir: {split_dir}")
    print(f"[INFO] Images found: {len(images)}")

    for img_path in tqdm(images, desc=f"Converting {split}"):
        xml_path = find_xml_for_image(split_dir, img_path)

        out_img_path = out_img_dir / img_path.name
        out_lbl_path = out_lbl_dir / f"{img_path.stem}.txt"

        copy_or_symlink_image(img_path, out_img_path, copy_images=copy_images)

        if xml_path is None:
            missing_xml += 1
            if empty_label_for_missing:
                out_lbl_path.write_text("", encoding="utf-8")
                labels_written += 1
                images_converted += 1
            continue

        xml_found += 1

        try:
            root = ET.parse(xml_path).getroot()
        except Exception as exc:
            print(f"[WARN] Could not parse XML {xml_path}: {exc}")
            if empty_label_for_missing:
                out_lbl_path.write_text("", encoding="utf-8")
                labels_written += 1
            continue

        xml_size = get_xml_image_size(root)

        if xml_size is not None:
            img_w, img_h = xml_size
        else:
            img_size = read_image_size(img_path)
            if img_size is None:
                print(f"[WARN] Could not read image size: {img_path}")
                continue
            img_w, img_h = img_size

        try:
            yolo_lines = parse_xml_to_yolo_lines(
                xml_path=xml_path,
                img_w=img_w,
                img_h=img_h,
                class_id=class_id,
                skip_difficult=skip_difficult,
            )
        except Exception as exc:
            print(f"[WARN] Failed converting {xml_path}: {exc}")
            yolo_lines = []

        out_lbl_path.write_text(
            "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
            encoding="utf-8",
        )

        images_converted += 1
        labels_written += 1
        boxes_written += len(yolo_lines)

    return {
        "split": split,
        "images_found": len(images),
        "images_converted": images_converted,
        "xml_found": xml_found,
        "labels_written": labels_written,
        "boxes_written": boxes_written,
        "missing_xml": missing_xml,
    }


def main():
    args = parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)

    print("=" * 80)
    print("DUT Anti-UAV XML -> YOLO Converter")
    print("=" * 80)
    print(f"Raw root : {raw_root}")
    print(f"Out root : {out_root}")
    print(f"Splits   : {args.splits}")
    print("=" * 80)

    summaries = []

    for split in args.splits:
        summary = convert_split(
            raw_root=raw_root,
            out_root=out_root,
            split=split,
            class_id=args.class_id,
            copy_images=args.copy_images,
            empty_label_for_missing=args.empty_label_for_missing,
            skip_difficult=args.skip_difficult,
        )
        summaries.append(summary)

    print("\n" + "=" * 80)
    print("Conversion summary")
    print("=" * 80)

    for s in summaries:
        print(
            f"{s['split']}: "
            f"images_found={s['images_found']}, "
            f"images_converted={s['images_converted']}, "
            f"xml_found={s['xml_found']}, "
            f"labels_written={s['labels_written']}, "
            f"boxes_written={s['boxes_written']}, "
            f"missing_xml={s['missing_xml']}"
        )

    print("=" * 80)


if __name__ == "__main__":
    main()