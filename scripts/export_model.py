"""Export YOLOv8-Pose PyTorch weights to static ONNX format for OpenCV/ONNXRuntime."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def export_pose_model(weights: str = "yolov8n-pose.pt", opset: int = 11, imgsz: int = 640) -> Path:
    model = YOLO(weights)
    exported_path = model.export(format="onnx", opset=opset, simplify=True, dynamic=False, imgsz=imgsz)
    return Path(exported_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLOv8-Pose model to ONNX")
    parser.add_argument("--weights", default="yolov8n-pose.pt", help="Ultralytics pose weights name or path")
    parser.add_argument("--opset", type=int, default=11, help="ONNX opset version (11 recommended for OpenCV DNN)")
    parser.add_argument("--imgsz", type=int, default=640, help="Static square input image size")
    args = parser.parse_args()

    out = export_pose_model(args.weights, args.opset, args.imgsz)
    print(f"Model exported successfully to: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
