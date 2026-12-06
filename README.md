# edge-cv-detection

<p align="center">
  <img src="assets/banner.svg" alt="edge-cv-detection — fp32 vs int8 object detection on CPU" width="880">
</p>

<p align="center">
  <a href="#-quickstart"><img src="https://img.shields.io/badge/python-3.14-blue" alt="python 3.14"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/tests-7%2F7%20passing-brightgreen" alt="tests 7/7 passing">
  <img src="https://img.shields.io/badge/onnxruntime-1.32.0-orange" alt="onnxruntime 1.32.0">
  <img src="https://img.shields.io/badge/hardware-CPU--only-success" alt="CPU-only">
  <img src="https://img.shields.io/badge/API%20keys-none-informational" alt="no API keys">
</p>

<p align="center">
  <img src="assets/demo.gif" alt="Animated demo: SSD MobileNet v1 detections appearing frame by frame on bus.jpg, zidane.jpg and a COCO val2017 frame" width="640">
</p>

---

**What it is.** A real-time object detector (SSD MobileNet v1, COCO-80) served
through ONNX Runtime on a plain desktop CPU, benchmarked honestly against its
own int8-quantized copy: per-stage latency (pre / infer / post), model size,
and cross-precision detection agreement. Every number in this README was
measured by `run_all.py` on this machine — nothing is estimated, invented, or
copied from a spec sheet.

**Why it matters.** Edge teams (truck-camera perception, Jetson vision, image
model serving) live and die by the accuracy-vs-cost-vs-latency triangle, and
most demos cherry-pick it. This one reports the triangle exactly as measured —
including the inconvenient result that *dynamic* int8 quantization makes the
model **3× smaller** but **~10× slower** on this x86 CPU, while deployment
knobs like score threshold and NMS turn out to be **latency-free**.

## 👀 What you see in 90 seconds

1. **The GIF above** — the fp32 detector finding a bus + people (bus.jpg),
   two managers on a touchline (zidane.jpg), and horses (COCO val2017),
   with boxes appearing one by one. Generated from real inference, not mocks.
2. **The table below** — where the milliseconds actually go, and what int8
   buys (and costs).
3. **`results/report.html`** — a standalone page with the full benchmark,
   deployment profiles, and annotated frames. No server needed; open it.

## 📊 Results (measured on this machine)

CPU: Intel x86-64 desktop · Python 3.14.3 · onnxruntime 1.32.0 · OpenCV 5.1.0 ·
5 images × 30 timed runs (median), frames resized to 300×300 (SSD-native).

| Model | Size (MB) | Pre (ms) | Infer (ms) | Post (ms) | Total (ms) | ≈ FPS |
|---|---:|---:|---:|---:|---:|---:|
| **fp32** | 29.3 | 0.63 | 30.68 | 0.08 | **31.47** | **~32** |
| **int8 (dynamic)** | 9.8 | 0.63 | 302.85 | 0.08 | **303.62** | **~3.3** |

<p align="center">
  <img src="assets/latency.svg" alt="Stacked pre/infer/post latency bars: fp32 31.5 ms total vs int8 303.6 ms" width="720">
</p>

**Accuracy proxy** (no ground truth ships with stock photos): fp32↔int8
detection agreement — same class, IoU ≥ 0.5, threshold 0.25 — is **87.0%**
mean over the 5-image set (100% on bus / zidane / coco_285, ~67% on the two
crowded COCO frames where low-score boxes multiply). Raw per-image numbers:
[`results/benchmark.json`](results/benchmark.json).

**Deployment profiles** (run on the deployed int8 model — the recall knobs an
edge engineer can turn without re-exporting):

| Profile | Score threshold | NMS IoU | Latency (ms) | Mean detections/image |
|---|---:|---:|---:|---:|
| sensitive | 0.2 | 0.5 | 303.4 | 4.2 |
| balanced | 0.4 | 0.45 | 296.7 | 3.0 |
| confident | 0.6 | 0.4 | 298.9 | 2.0 |

> The sweep's key finding: latency is *threshold-invariant* — the graph
> computes a fixed candidate set, so thresholds/NMS are a free recall knob.
> The expensive knobs are model precision and input resolution.

## 🏗 Architecture

```mermaid
flowchart LR
    A["data/*.jpg<br/>sample frames"] --> B["preprocess<br/>resize 300×300 · BGR→RGB<br/>uint8 NHWC"]
    B --> C{"ONNX Runtime<br/>CPUExecutionProvider"}
    Q["onnxruntime.quantization<br/>quantize_dynamic (int8)<br/>build-time only"] -.->|one-time| C2
    C --> C1["fp32 graph<br/>29.3 MB"]
    C --> C2["int8 graph<br/>9.8 MB"]
    C1 --> D["postprocess<br/>score threshold + NMS"]
    C2 --> D
    D --> E["results/benchmark.json<br/>per-stage latency · agreement"]
    D --> F["annotated frames ·<br/>report.html · demo.gif"]
```

`src/detector.py` (inference wrapper) · `src/quantize.py` (int8 build) ·
`src/benchmark.py` (stage timing + agreement) · `src/sweep.py` (profiles) ·
`src/report.py` (HTML) — orchestrated by `run_all.py`.

## 🚀 Quickstart

```bash
git clone <this-repo> && cd edge-cv-detection
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
python scripts/download_assets.py   # ~39 MB: model + 5 sample images (one-time)
python run_all.py                   # benchmark → results/ + annotated frames + report
python scripts/make_gif.py          # regenerate the animated demo (optional)
python -m unittest discover tests   # 7 tests
```

Runtime is fully offline after the one-time asset download — no API keys, no
cloud calls, no GPU.

## 🧪 Verified by execution

- `python run_all.py` — runs the full pipeline end to end on this machine;
  the numbers in the tables above are its output on the committed
  `results/benchmark.json`.
- `python -m unittest discover tests` — **7/7 passing** (detector loads and
  detects, scores/boxes in range, deterministic reruns, IoU unit tests).
- Annotated frames in `results/annotated/` are real OpenCV drawings of real
  detections (bus 0.99, person 0.99, person 0.93 on bus.jpg).

## ⚠️ Honest limitations

- **No mAP.** There is no labelled ground truth for these images, so
  "accuracy" is fp32↔int8 agreement — a consistency proxy, not mAP. On a
  labelled set (COCO val), compute real mAP before quoting accuracy anywhere.
- **Dynamic int8 ≠ static int8.** Weight-only dynamic quantization dequantizes
  at runtime; production edge stacks (TensorRT, OpenVINO, TFLite) deploy
  static QDQ quantization with a calibration set, which is where real int8
  speedups come from. This demo quantifies the trade-off honestly instead of
  pretending.
- **Small test set.** 5 visually diverse images, not a statistical sample.
- **Latency numbers are machine-specific.** Re-run `run_all.py` on your
  hardware; expect different absolute numbers, same qualitative story.
- The profile sweep applies threshold/NMS in post-processing; the SSD graph
  also runs its own internal NMS.

## Author

**Zakaria Lourghi** · [github.com/ZakLr](https://github.com/ZakLr) ·
z.lourghi@esi-sba.dz
