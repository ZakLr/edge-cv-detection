"""Deployment-profile sweep: how score threshold and NMS IoU change cost.

The SSD graph already contains its own internal NMS, so every profile runs
the same graph at a low internal threshold and then applies the profile's
score threshold + NMS in post-processing (the knobs an edge engineer can
actually turn without re-exporting the model).
"""
import time

import cv2
import numpy as np

from .detector import iou


def postprocess(dets, score_threshold: float, nms_iou: float) -> list:
    keep = [d for d in dets if d["score"] >= score_threshold]
    if not keep:
        return []
    boxes = np.array([d["box"] for d in keep], dtype=np.float32)
    scores = np.array([d["score"] for d in keep], dtype=np.float32)
    idx = cv2.dnn.NMSBoxes(
        boxes.tolist(), scores.tolist(), score_threshold, nms_iou
    )
    idx = np.array(idx).reshape(-1) if len(idx) else []
    return [keep[i] for i in idx]


def sweep(detector, images: dict, profiles: list) -> list:
    """Median end-to-end detect() latency per profile, over all images."""
    rows = []
    for prof in profiles:
        lat, counts = [], []
        for img in images.values():
            for _ in range(prof.get("repeats", 10)):
                t0 = time.perf_counter()
                raw = detector.detect(img, score_threshold=0.05)
                keep = postprocess(raw, prof["score_threshold"],
                                   prof["nms_iou"])
                lat.append((time.perf_counter() - t0) * 1e3)
                counts.append(len(keep))
        rows.append({
            "profile": prof["name"],
            "score_threshold": prof["score_threshold"],
            "nms_iou": prof["nms_iou"],
            "latency_ms": float(np.median(lat)),
            "mean_detections": float(np.mean(counts)),
        })
    return rows
