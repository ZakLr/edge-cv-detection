"""Download model weights and sample images once, at build time.

Everything is fetched from public, keyless sources:
  - SSD MobileNet v1 ONNX export  (ONNX model zoo, Apache-2.0)
  - sample photos                 (Ultralytics YOLO demo assets)
Runtime itself is fully offline after this script has run once.
"""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ASSETS = {
    "models/ssd_mobilenet_v1_10.onnx": (
        "https://github.com/onnx/models/raw/main/validated/vision/"
        "object_detection_segmentation/ssd-mobilenetv1/model/"
        "ssd_mobilenet_v1_10.onnx"
    ),
    "data/bus.jpg": (
        "https://raw.githubusercontent.com/ultralytics/yolov5/master/"
        "data/images/bus.jpg"
    ),
    "data/zidane.jpg": (
        "https://raw.githubusercontent.com/ultralytics/yolov5/master/"
        "data/images/zidane.jpg"
    ),
    "data/coco_000000000139.jpg": (
        "http://images.cocodataset.org/val2017/000000000139.jpg"
    ),
    "data/coco_000000000285.jpg": (
        "http://images.cocodataset.org/val2017/000000000285.jpg"
    ),
    "data/coco_000000000632.jpg": (
        "http://images.cocodataset.org/val2017/000000000632.jpg"
    ),
}


def main() -> int:
    missing = 0
    for rel, url in ASSETS.items():
        dst = ROOT / rel
        if dst.exists():
            print(f"ok      {rel}")
            continue
        print(f"fetch   {rel} ...", end=" ", flush=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(url, dst)
            print("done")
        except Exception as exc:
            missing += 1
            print(f"FAILED ({exc})")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
