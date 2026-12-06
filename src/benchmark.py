"""Stage-level latency benchmark for one detector on a set of images."""
import time

import numpy as np

from .detector import iou


def benchmark(detector, images: dict, warmup: int = 5, repeats: int = 30) -> dict:
    """Measure per-stage latency of `detector` over `images`.

    images: {name: BGR ndarray}. Returns aggregate + per-image latency stats.
    """
    # Warmup (graph optimisation, memory allocation) is not timed.
    for _ in range(warmup):
        for img in images.values():
            detector.detect(img)

    per_image = {}
    for name, img in images.items():
        pre, infer, post = [], [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            inp = detector.preprocess(img)
            t1 = time.perf_counter()
            out = detector.session.run(detector.output_names,
                                       {detector.input_name: inp})
            t2 = time.perf_counter()
            n = int(out[3][0])
            boxes, scores, classes = out[0][0][:n], out[1][0][:n], out[2][0][:n]
            keep = scores >= 0.5
            _ = boxes[keep], scores[keep], classes[keep]
            t3 = time.perf_counter()
            pre.append((t1 - t0) * 1e3)
            infer.append((t2 - t1) * 1e3)
            post.append((t3 - t2) * 1e3)
        per_image[name] = {
            "pre_ms": float(np.median(pre)),
            "infer_ms": float(np.median(infer)),
            "post_ms": float(np.median(post)),
            "total_ms": float(np.median(np.array(pre) + np.array(infer)
                                        + np.array(post))),
        }

    agg = {k: float(np.mean([v[k] for v in per_image.values()]))
           for k in ("pre_ms", "infer_ms", "post_ms", "total_ms")}
    return {"per_image": per_image, "aggregate": agg}


def agreement(dets_a: list, dets_b: list, iou_threshold: float = 0.5) -> float:
    """Fraction of A's detections matched by a same-class B detection (IoU)."""
    if not dets_a:
        return 1.0
    matched = 0
    for da in dets_a:
        best = 0.0
        for db in dets_b:
            if da["class_id"] != db["class_id"]:
                continue
            best = max(best, iou(da["box"], db["box"]))
        if best >= iou_threshold:
            matched += 1
    return matched / len(dets_a)
