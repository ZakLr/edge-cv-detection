"""Generate assets/demo.gif — real detections appearing frame by frame.

Runs the fp32 SSD detector on the sample images, then renders an animated
sequence: a scan-line sweep, detections popping in one at a time, and a
stats card per image. Frames are drawn with OpenCV, assembled with Pillow.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from src.detector import Detector, draw_detections  # noqa: E402

ROOT = HERE
FP32 = ROOT / "models" / "ssd_mobilenet_v1_10.onnx"
OUT = ROOT / "assets" / "demo.gif"

FRAME_MS = 550

# name -> overlay caption (measured fp32 medians from results/benchmark.json)
SHOWCASE = [
    ("bus", "bus.jpg · 31.5 ms/frame · ~32 FPS"),
    ("zidane", "zidane.jpg · CPU · fp32 SSD MobileNet v1"),
    ("coco_000000000139", "COCO val2017 · threshold 0.25"),
]


def scanline_frame(img: np.ndarray, frac: float) -> np.ndarray:
    out = img.copy()
    y = int(frac * out.shape[0])
    cv2.line(out, (0, y), (out.shape[1], y), (80, 200, 120), 2, cv2.LINE_AA)
    cv2.putText(out, "SCANNING", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (80, 200, 120), 2, cv2.LINE_AA)
    return out


def counter_frame(img: np.ndarray, n: int) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, out.shape[0] - 34), (230, out.shape[0]),
                  (13, 17, 23), -1)
    cv2.putText(out, f"detections: {n}", (10, out.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 200, 120), 2, cv2.LINE_AA)
    return out


def title_bar(img: np.ndarray, caption: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (13, 17, 23), -1)
    cv2.putText(out, caption, (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (232, 234, 237), 1, cv2.LINE_AA)
    return out


CANVAS = (640, 480)


def letterbox(img: np.ndarray) -> np.ndarray:
    """Fit the image on a fixed dark canvas (uniform GIF frame size)."""
    h, w = img.shape[:2]
    scale = min(CANVAS[0] / w, CANVAS[1] / h)
    resized = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    canvas = np.full((CANVAS[1], CANVAS[0], 3), (13, 17, 23),
                     dtype=np.uint8)
    y = (CANVAS[1] - resized.shape[0]) // 2
    x = (CANVAS[0] - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def main() -> None:
    det = Detector(FP32)
    frames = []

    for name, caption in SHOWCASE:
        path = ROOT / "data" / f"{name}.jpg"
        img = cv2.imread(str(path))
        img = letterbox(img)

        dets = det.detect(img, score_threshold=0.25)
        dets = [d for d in dets if d["score"] >= 0.25]

        # scan sweep
        for frac in (0.25, 0.55, 0.8):
            frames.append(title_bar(scanline_frame(img, frac), caption))
        # detections appear one by one
        for i in range(1, len(dets) + 1):
            f = draw_detections(img, dets[:i], min_score=0.25)
            f = title_bar(f, caption)
            frames.append(counter_frame(f, i))
        # final stats card, held longer
        stats = f"{caption}   |   fp32 SSD · int8 variant: 3x smaller"
        frames.append(counter_frame(title_bar(img.copy(), stats), len(dets)))

    pil_frames = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                  for f in frames]
    n = len(pil_frames)
    durations = [FRAME_MS] * n
    for i in range(n):  # hold each stats card longer
        if (i + 1) % 12 == 0 or i == n - 1:
            durations[i] = 1800
    OUT.parent.mkdir(exist_ok=True)
    pil_frames[0].save(OUT, save_all=True, append_images=pil_frames[1:],
                       duration=durations, loop=0)
    print(f"wrote {OUT} ({OUT.stat().st_size/1e3:.0f} KB, "
          f"{len(pil_frames)} frames)")


if __name__ == "__main__":
    main()
