"""End-to-end edge detection benchmark: fp32 SSD vs int8 dynamic-quantized.

Produces results/benchmark.json, annotated example images, and the inputs
for report.html. Deterministic: no RNG is used anywhere in the pipeline.
"""
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent  # demo root
sys.path.insert(0, str(HERE))

from src.detector import Detector, draw_detections  # noqa: E402
from src.benchmark import benchmark, agreement  # noqa: E402
from src.quantize import quantize  # noqa: E402
from src.sweep import sweep  # noqa: E402

DATA = HERE / "data"
RESULTS = HERE / "results"
ANNOTATED = RESULTS / "annotated"
FP32_MODEL = HERE / "models" / "ssd_mobilenet_v1_10.onnx"
INT8_MODEL = HERE / "models" / "ssd_mobilenet_v1_10.int8.onnx"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    ANNOTATED.mkdir(exist_ok=True)

    images = {}
    for path in sorted(DATA.glob("*.jpg")):
        img = cv2.imread(str(path))
        if img is not None:
            images[path.stem] = img
    print(f"[1/5] loaded {len(images)} images: {', '.join(images)}")

    fp32 = Detector(FP32_MODEL)
    print(f"[2/5] fp32 session ready (model {FP32_MODEL.stat().st_size/1e6:.1f} MB)")

    int8 = None
    quant_info = None
    try:
        info = quantize(str(FP32_MODEL), str(INT8_MODEL))
        quant_info = info
        if info["ok"]:
            int8 = Detector(INT8_MODEL)
            print(f"[3/5] int8 model built: {info['int8_mb']} MB "
                  f"(fp32: {info['fp32_mb']} MB)")
        else:
            print(f"[3/5] quantization failed: {info['error']}")
    except Exception as exc:
        print(f"[3/5] quantization unavailable: {exc}")

    # ---- per-image detections and cross-precision agreement -------------
    per_image, agreements = {}, []
    for name, img in images.items():
        d32 = fp32.detect(img, score_threshold=0.25)
        per_image[name] = {"fp32": d32}
        if int8 is not None:
            d8 = int8.detect(img, score_threshold=0.25)
            per_image[name]["int8"] = d8
            per_image[name]["agreement"] = agreement(d32, d8)
            agreements.append(per_image[name]["agreement"])
        print(f"    {name}: fp32={len(d32)} dets"
              + (f", int8={len(per_image[name]['int8'])} dets, "
                 f"agree={per_image[name]['agreement']:.2f}"
                 if int8 else ""))

    # ---- stage latency benchmark ----------------------------------------
    lat32 = benchmark(fp32, images, warmup=5, repeats=30)
    lat8 = benchmark(int8, images, warmup=5, repeats=30) if int8 else None

    # ---- deployment-profile sweep on the deployed (int8) model -----------
    profiles = [
        {"name": "sensitive", "score_threshold": 0.2, "nms_iou": 0.5},
        {"name": "balanced", "score_threshold": 0.4, "nms_iou": 0.45},
        {"name": "confident", "score_threshold": 0.6, "nms_iou": 0.4},
    ]
    profile_rows = sweep(int8 if int8 else fp32, images, profiles)

    # ---- annotated example images ----------------------------------------
    for name in list(images)[:3]:
        dets = per_image[name]["fp32"]
        vis = draw_detections(images[name], dets, min_score=0.25)
        cv2.imwrite(str(ANNOTATED / f"{name}.jpg"), vis,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

    # ---- persist ----------------------------------------------------------
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "onnxruntime": __import__("onnxruntime").__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
    }
    out = {
        "models": {
            "fp32": {"path": FP32_MODEL.name,
                     "size_mb": round(FP32_MODEL.stat().st_size / 1e6, 2)},
            **({} if int8 is None else {
                "int8": {"path": INT8_MODEL.name,
                         "size_mb": round(INT8_MODEL.stat().st_size / 1e6, 2)}}),
        },
        "latency": {"fp32": lat32, "int8": lat8},
        "per_image": per_image,
        "profiles": profile_rows,
        "mean_agreement_int8_vs_fp32": (float(np.mean(agreements))
                                        if agreements else None),
        "environment": env,
        "images": sorted(images),
        "quantization": quant_info,
    }
    (RESULTS / "benchmark.json").write_text(json.dumps(out, indent=2))
    print(f"[4/5] wrote {RESULTS/'benchmark.json'}")

    from src.report import build_report
    build_report(out, RESULTS / "report.html")
    print(f"[5/5] wrote {RESULTS/'report.html'}")


if __name__ == "__main__":
    main()
