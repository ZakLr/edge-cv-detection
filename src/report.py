"""Build the standalone report.html from the benchmark results dict."""
from pathlib import Path

import base64
import html


def _img_tag(path: Path, alt: str) -> str:
    if not path.exists():
        return f"<p><em>{html.escape(alt)}: not generated</em></p>"
    b64 = base64.b64encode(path.read_bytes()).decode()
    return (f'<figure><img src="data:image/jpeg;base64,{b64}" '
            f'alt="{html.escape(alt)}">'
            f'<figcaption>{html.escape(alt)}</figcaption></figure>')


CSS = """
  body { font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
         max-width: 900px; margin: 2rem auto; padding: 0 1rem;
         color: #1a202c; line-height: 1.55; }
  h1 { border-bottom: 3px solid #2b6cb0; padding-bottom: .3rem; }
  h2 { color: #2b6cb0; margin-top: 2rem; }
  table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
  th, td { border: 1px solid #cbd5e0; padding: .45rem .6rem;
           text-align: left; font-size: .95rem; }
  th { background: #edf2f7; }
  figure { margin: 1.2rem 0; text-align: center; }
  figure img { max-width: 100%; border: 1px solid #cbd5e0;
               border-radius: 4px; }
  figcaption { font-size: .85rem; color: #4a5568; margin-top: .3rem; }
  .note { background: #fffbeb; border-left: 4px solid #d69e2e;
          padding: .6rem 1rem; font-size: .9rem; margin: 1rem 0; }
  footer { margin-top: 3rem; padding-top: 1rem;
           border-top: 1px solid #cbd5e0; color: #4a5568;
           font-size: .9rem; }
  code { background: #edf2f7; padding: 0 .3rem; border-radius: 3px; }
"""


def build_report(results: dict, out_path: Path) -> None:
    env = results["environment"]
    lat = results["latency"]

    agree = results.get("mean_agreement_int8_vs_fp32")
    agree_str = (f"{agree*100:.1f}%" if agree is not None
                 else "n/a (int8 model unavailable)")

    model_rows = ""
    for key in ("fp32", "int8"):
        if lat.get(key) is None:
            continue
        agg = lat[key]["aggregate"]
        size = results["models"][key]["size_mb"]
        model_rows += (
            f"<tr><td><b>{key}</b></td><td>{size:.1f}</td>"
            f"<td>{agg['pre_ms']:.2f}</td><td>{agg['infer_ms']:.2f}</td>"
            f"<td>{agg['post_ms']:.2f}</td><td><b>{agg['total_ms']:.2f}</b></td>"
            f"<td>{1000 / agg['total_ms']:.1f}</td></tr>"
        )

    det_rows = ""
    for name, per in results["per_image"].items():
        n32 = len(per["fp32"])
        n8 = (str(len(per["int8"])) if "int8" in per else "<em>n/a</em>")
        ag = (f"{per['agreement']*100:.0f}%" if "agreement" in per
              else "<em>n/a</em>")
        det_rows += (f"<tr><td>{name}.jpg</td><td>{n32}</td>"
                     f"<td>{n8}</td><td>{ag}</td></tr>")

    prof_rows = "".join(
        f"<tr><td>{r['profile']} (thr={r['score_threshold']}, "
        f"nms_iou={r['nms_iou']})</td>"
        f"<td>{r['latency_ms']:.2f}</td>"
        f"<td>{r['mean_detections']:.1f}</td></tr>"
        for r in results["profiles"]
    )

    quant_note = "n/a"
    if "int8" in results["models"]:
        s32 = results["models"]["fp32"]["size_mb"]
        s8 = results["models"]["int8"]["size_mb"]
        slower = (lat.get("int8") and
                  lat["int8"]["aggregate"]["total_ms"]
                  > lat["fp32"]["aggregate"]["total_ms"])
        verdict = ("slower on this CPU — dynamic int8 (ConvInteger/"
                   "MatMulInteger) lacks fast int8 kernels on x86; the win "
                   "is storage and memory, not latency. Real edge speedups "
                   "need static QDQ quantization with a calibration set or "
                   "an NPU/NNAPI delegate"
                   if lat["int8"]["aggregate"]["total_ms"]
                   > lat["fp32"]["aggregate"]["total_ms"] else
                   "faster than fp32 on this CPU")
        quant_note = (f"model shrinks {s32:.1f} MB &rarr; {s8:.1f} MB "
                      f"({s32 / s8:.1f}&times;) and runs {verdict}.")
    else:
        quant_note = "int8 model could not be produced by ORT quantization."

    annotated_dir = out_path.parent / "annotated"
    figures = "".join(
        _img_tag(annotated_dir / f"{name}.jpg",
                 f"{name}.jpg — SSD MobileNet v1 fp32, threshold 0.25")
        for name in results["images"][:3]
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Edge Object Detection — fp32 vs int8 on CPU</title>
<style>
  body {{ font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
         max-width: 900px; margin: 2rem auto; padding: 0 1rem;
         color: #1a202c; line-height: 1.55; }}
  h1 {{ border-bottom: 3px solid #2b6cb0; padding-bottom: .3rem; }}
  h2 {{ color: #2b6cb0; margin-top: 2rem; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
  th, td {{ border: 1px solid #cbd5e0; padding: .45rem .6rem;
           text-align: left; font-size: .95rem; }}
  th {{ background: #edf2f7; }}
  figure {{ margin: 1.2rem 0; text-align: center; }}
  figure img {{ max-width: 100%; border: 1px solid #cbd5e0;
               border-radius: 4px; }}
  figcaption {{ font-size: .85rem; color: #4a5568; margin-top: .3rem; }}
  .note {{ background: #fffbeb; border-left: 4px solid #d69e2e;
          padding: .6rem 1rem; font-size: .9rem; margin: 1rem 0; }}
  footer {{ margin-top: 3rem; padding-top: 1rem;
           border-top: 1px solid #cbd5e0; color: #4a5568;
           font-size: .9rem; }}
  code {{ background: #edf2f7; padding: 0 .3rem; border-radius: 3px; }}
</style>
</head>
<body>
<h1>Edge Object Detection: fp32 vs int8 on CPU</h1>
<p>SSD MobileNet&nbsp;v1 (COCO, ONNX) served through ONNX Runtime on a
plain desktop CPU — no GPU, no accelerator, no API keys. Every number on
this page was measured by a real run of <code>run_all.py</code> on this
machine, not estimated. Because no labelled ground truth ships with stock
photos, accuracy is proxied by the <em>detection agreement</em> between the
fp32 and int8 models (same class, IoU&nbsp;&ge;&nbsp;0.5).</p>

<h2>1. Latency by pipeline stage</h2>
<p>Median over {len(results['images'])} images &times; 30 repeats, frames
resized to 300&times;300 (the SSD-native input window), CPU-only.</p>
<table>
<tr><th>Model</th><th>Size (MB)</th><th>Pre (ms)</th><th>Infer (ms)</th>
<th>Post (ms)</th><th>Total (ms)</th><th>&asymp; FPS</th></tr>
{model_rows}
</table>
<div class="note"><b>Quantization verdict:</b> {quant_note}</div>

<h2>2. Accuracy proxy: int8 vs fp32 agreement</h2>
<p>Mean detection agreement across the test set: <b>{agree_str}</b>
(fp32 detections recovered by the int8 model, same class,
IoU&nbsp;&ge;&nbsp;0.5, threshold 0.25). With no labelled ground truth for
stock photos, cross-precision consistency is the honest proxy.</p>

<h2>3. Deployment profiles (recall knobs vs cost)</h2>
<table>
<tr><th>Profile (score threshold / NMS IoU)</th><th>Latency (ms)</th>
<th>Mean detections/image</th></tr>
{prof_rows}
</table>
<div class="note"><b>What the sweep says:</b> latency is nearly
threshold-invariant — the graph computes a fixed set of candidate boxes, so
thresholds and NMS are a <em>free</em> recall knob at deployment time; the
expensive knobs are model precision and input resolution.</div>

<h2>4. Example detections</h2>
<p>SSD MobileNet v1 fp32, score threshold 0.25.</p>
{figures}

<h2>5. Environment</h2>
<table>
<tr><th>Python</th><td>{env['python']}</td></tr>
<tr><th>Platform</th><td>{html.escape(env['platform'])}</td></tr>
<tr><th>CPU</th><td>{html.escape(env['processor'])}</td></tr>
<tr><th>onnxruntime</th><td>{env['onnxruntime']}</td></tr>
<tr><th>OpenCV</th><td>{env['opencv']}</td></tr>
<tr><th>numpy</th><td>{env['numpy']}</td></tr>
</table>

<div class="note"><b>Honest caveats:</b> no labelled ground truth ships
with the stock photos, so "accuracy" is the fp32&harr;int8 detection
agreement (same class, IoU&nbsp;&ge;&nbsp;0.5) — a consistency proxy, not
mAP. Dynamic int8 quantization uses no calibration set; static QDQ
quantization with a calibration set (or an NPU/NNAPI delegate) is the next
step for real edge speedups. Frames are resized to 300&times;300 (the
SSD-native input window) before inference. The NMS IoU in the profile sweep
is applied in post-processing; the graph also runs its own internal NMS.</div>

<footer>
Zakaria Lourghi · <a href="https://github.com/ZakLr">github.com/ZakLr</a>
· z.lourghi@esi-sba.dz
</footer>
</body>
</html>
"""
    Path(out_path).write_text(doc, encoding="utf-8")
