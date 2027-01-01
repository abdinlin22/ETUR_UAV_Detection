from ultralytics import YOLO
import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description="Train a YOLO-based UAV detector.")

    parser.add_argument("--data", type=str, default="configs/data_anti_uav.yaml")
    parser.add_argument("--model", type=str, default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--name", type=str, default="yolo11n_anti_uav")
    parser.add_argument("--project", type=str, default="outputs/runs")

    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    print("=" * 80)
    print("YOLOv11n UAV Training")
    print("=" * 80)
    print(f"Data    : {args.data}")
    print(f"Model   : {args.model}")
    print(f"Epochs  : {args.epochs}")
    print(f"imgsz   : {args.imgsz}")
    print(f"batch   : {args.batch}")
    print(f"device  : {args.device}")
    print(f"project : {args.project}")
    print(f"name    : {args.name}")
    print("=" * 80)

    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=4,
        patience=20,
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        mosaic=1.0,
        mixup=0.1,
        degrees=10,
        scale=0.5,
        translate=0.05,
        fliplr=0.5,
        close_mosaic=10,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()