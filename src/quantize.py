"""Build an int8 dynamic-quantized copy of the SSD model.

Dynamic quantization rewrites the float weights of MatMul/Gemm-style ops to
int8 (dequantised on the fly at inference), which is the cheapest honest
"quantised edge model" we can produce on a CPU-only machine without a
calibration dataset. If ORT refuses to quantise this graph the fallback is
reported instead of faked.
"""
import os


def quantize(fp32_path: str, int8_path: str) -> dict:
    """Dynamic-range quantise the ONNX graph. Returns a size/ok record."""
    from onnxruntime.quantization import quantize_dynamic, QuantType

    if os.path.exists(int8_path):
        os.remove(int8_path)
    ok, error = True, None
    try:
        quantize_dynamic(
            fp32_path, int8_path,
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
        ok = os.path.exists(int8_path)
    except Exception as exc:  # noqa: BLE001 - report anything ORT raises
        ok, error = False, str(exc)
    return {
        "ok": ok,
        "error": error,
        "fp32_mb": round(os.path.getsize(fp32_path) / 1e6, 2),
        "int8_mb": (round(os.path.getsize(int8_path) / 1e6, 2)
                    if os.path.exists(int8_path) else None),
    }
