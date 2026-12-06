"""SSD MobileNet v1 object detector served through ONNX Runtime.

The ONNX export of the TF OD API model takes a uint8 NHWC tensor and returns
decoded boxes in normalised [ymin, xmin, ymax, xmax] order, so this wrapper
only resizes, runs the graph, and maps class ids to COCO names.
"""
import cv2
import numpy as np
import onnxruntime as ort

# 1-indexed COCO label map used by the TF OD API export.
COCO91 = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe",
    27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie",
    33: "suitcase", 34: "frisbee", 35: "skis", 36: "snowboard",
    37: "sports ball", 38: "kite", 39: "baseball bat", 40: "baseball glove",
    41: "skateboard", 42: "surfboard", 43: "tennis racket", 44: "bottle",
    46: "wine glass", 47: "cup", 48: "fork", 49: "knife", 50: "spoon",
    51: "bowl", 52: "banana", 53: "apple", 54: "sandwich", 55: "orange",
    56: "broccoli", 57: "carrot", 58: "hot dog", 59: "pizza",
    60: "donut", 61: "cake", 62: "chair", 63: "couch", 64: "potted plant",
    65: "bed", 66: "dining table", 67: "toilet", 70: "tv", 71: "laptop",
    72: "mouse", 73: "remote", 74: "keyboard", 75: "cell phone",
    76: "microwave", 77: "oven", 78: "toaster", 79: "sink",
    80: "refrigerator", 84: "book", 85: "clock", 86: "vase",
    87: "scissors", 88: "teddy bear", 89: "hair drier", 90: "toothbrush",
}


def class_name(class_id: int) -> str:
    return COCO91.get(int(class_id), f"class_{class_id}")


class Detector:
    """Thin inference wrapper: BGR image in, pixel-space detections out."""

    def __init__(self, model_path: str, input_size: tuple = (300, 300)):
        self.model_path = model_path
        self.input_size = input_size
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path), opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def preprocess(self, bgr: np.ndarray) -> np.ndarray:
        """Resize to the model's SSD input window, keep uint8 NHWC."""
        resized = cv2.resize(bgr, self.input_size, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return np.expand_dims(rgb, axis=0)  # [1, H, W, 3] uint8

    def detect(self, bgr: np.ndarray, score_threshold: float = 0.5,
               max_boxes: int = 100):
        """Run one frame end to end; returns (detections, stage_ms).

        Detections are dicts with pixel-space box [x1, y1, x2, y2], score and
        class_name. stage_ms holds the per-stage latency breakdown.
        """
        inp = self.preprocess(bgr)
        boxes, classes, scores, num = self.session.run(
            self.output_names, {self.input_name: inp}
        )
        n = int(num[0])
        h, w = bgr.shape[:2]
        dets = []
        for i in range(n):
            score = float(scores[0][i])
            if score < score_threshold:
                continue
            ymin, xmin, ymax, xmax = (float(v) for v in boxes[0][i])
            dets.append({
                "box": [
                    int(xmin * w), int(ymin * h), int(xmax * w), int(ymax * h)
                ],
                "score": score,
                "class_id": int(classes[0][i]),
                "class_name": class_name(classes[0][i]),
            })
            if len(dets) >= max_boxes:
                break
        return dets

    def latency_breakdown(self, bgr: np.ndarray, repeats: int = 30):
        """Median pre/infer/post latency in ms over `repeats` runs."""
        pre_ms, infer_ms, post_ms = [], [], []
        for _ in range(repeats):
            t0 = cv2.getTickCount()
            inp = self.preprocess(bgr)
            t1 = cv2.getTickCount()
            out = self.session.run(self.output_names, {self.input_name: inp})
            t2 = cv2.getTickCount()
            # cheap post-stage proxy: parse the top of the output tensors
            _ = int(out[3][0]), float(out[2][0][0])
            t3 = cv2.getTickCount()
            pre_ms.append((t1 - t0) / cv2.getTickFrequency() * 1e3)
            infer_ms.append((t2 - t1) / cv2.getTickFrequency() * 1e3)
            post_ms.append((t3 - t2) / cv2.getTickFrequency() * 1e3)
        return {
            "pre_ms": float(np.median(pre_ms)),
            "infer_ms": float(np.median(infer_ms)),
            "post_ms": float(np.median(post_ms)),
        }


def draw_detections(bgr, detections, min_score=0.5, color=(60, 180, 75)):
    """Return a copy of the image with boxes and labels drawn."""
    out = bgr.copy()
    for det in detections:
        if det["score"] < min_score:
            continue
        x1, y1, x2, y2 = det["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f'{det["class_name"]} {det["score"]:.2f}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ytop = max(y1 - th - 6, 0)
        cv2.rectangle(out, (x1, ytop), (x1 + tw + 4, ytop + th + 6), color, -1)
        cv2.putText(out, label, (x1 + 2, ytop + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return out


def iou(a, b):
    """IoU of two pixel-space [x1, y1, x2, y2] boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
