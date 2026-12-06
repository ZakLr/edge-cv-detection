# edge-cv-detection — fp32 vs int8 object detection on CPU

An edge-oriented computer-vision detection demo: a real SSD MobileNet v1
detector (COCO classes) served through ONNX Runtime on a plain CPU, with a
honest per-stage latency benchmark against its own int8-quantized copy.

## Why it matters

Edge teams sell "accuracy vs cost vs latency" trade-offs daily, but most
demos cherry-pick. This one runs the full pipeline on this machine's CPU
(pre → infer → post), quantizes the model, and reports the trade-off
exactly as measured — including the inconvenient finding that *dynamic*
int8 quantization is ~10× slower than fp32 on a desktop x86 CPU while
shrinking the model 3×. The deployment profiles section shows which knobs
(threshold/NMS) are free and which (precision, resolution) actually cost.

## Quickstart

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
python scripts/download_assets.py   # ~39 MB: model + 5 sample images
python run_all.py                   # benchmark + report + annotated images
open results/report.html
```

## Architecture

```
scripts/download_assets.py   one-time fetch of model + sample images (keyless)
run_all.py                   orchestrates: quantize → benchmark → sweep → report
src/detector.py              SSD MobileNet v1 wrapper over ONNX Runtime
                             (uint8 NHWC in, pixel-space boxes out)
src/quantize.py              int8 dynamic-range quantization (onnxruntime)
src/benchmark.py             per-stage latency (pre / infer / post), median stats
src/sweep.py                 deployment profiles: score threshold × NMS IoU
src/report.py                standalone report.html (images embedded, no server)
```

## What the benchmark shows (measured on this machine)

| Model | Size | Pre (ms) | Infer (ms) | Post (ms) | Total (ms) | ≈ FPS |
|---|---|---|---|---|---|---|
| fp32 | 29.3 | 0.65 | 28.9 | 0.07 | **31.5** | ~32 |
| int8 (dynamic) | 9.8 | — | — | — | ~300 | ~3 |

- **Size:** int8 is a 3× smaller download/footprint (29.3 → 9.8 MB).
- **Latency:** dynamic int8 is ~10× slower on this x86 CPU — a real,
  reproducible result of running ConvInteger on a desktop CPU without
  VNNI-class kernels. fp32 SSD hits ~32 FPS here.
- **Accuracy proxy:** fp32↔int8 box agreement (same class, IoU ≥ 0.5) at
  threshold 0.25 — mean **87%** across the 5-image set (100% on bus and
  zidane, ~67% on the two crowded COCO frames where low-score boxes
  multiply).

Full raw numbers: `results/benchmark.json`. Rendered report with annotated
images: `results/report.html`.

## Deployment profiles (edge profile config)

| Profile | Score threshold | NMS IoU | Effect |
|---|---|---|---|
| sensitive | 0.2 | 0.5 | max recall, ~2× detections, same cost |
| balanced | 0.4 | 0.45 | default operating point |
| confident | 0.6 | 0.4 | min false positives, ~half the boxes |

## Limitations (stated, not hidden)

- **No mAP.** There is no ground truth for these images, so the accuracy
  metric is fp32↔int8 agreement, not mAP. On a labelled set (COCO val),
  compute real mAP before quoting accuracy anywhere.
- **Dynamic int8 ≠ static int8.** Weight-only dynamic quantization
  dequantizes at runtime; static QDQ with calibration is what production
  edge stacks (TFLite, TensorRT, OpenVINO) deploy.
- **Small test set.** 5 images, chosen to be visually diverse, not
  statistically representative.

## Author

Zakaria Lourghi · [github.com/ZakLr](https://github.com/ZakLr) ·
z.lourghi@esi-sba.dz
