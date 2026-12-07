"""Part 4: export the float32 baseline and distilled student to ONNX with torch.onnx.export,
check the ONNX outputs match PyTorch within 1e-4, then measure ONNX Runtime latency vs PyTorch.
Extra: ONNX Runtime's own dynamic int8 quantization of the exported baseline."""
import inspect
import json
import os

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import RESULTS, load_lab7, test_loader, evaluate, interleaved_latency

TOL = 1e-4


def export(model, path):
    kw = dict(input_names=["input"], output_names=["logits"], opset_version=17,
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False          # classic TorchScript exporter (newer torch defaults to dynamo)
    torch.onnx.export(model, torch.randn(1, 1, 28, 28), path, **kw)
    onnx.checker.check_model(onnx.load(path))


def ort_session(path):
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


@torch.no_grad()
def compare(model, sess, loader):
    """Max |PyTorch - ONNX| over the whole test set, argmax agreement and ONNX accuracy."""
    max_diff, agree, correct, n = 0.0, 0, 0, 0
    for x, y in loader:
        pt = model(x).numpy()
        ox = sess.run(None, {"input": x.numpy()})[0]
        max_diff = max(max_diff, float(np.abs(pt - ox).max()))
        agree += int((pt.argmax(1) == ox.argmax(1)).sum())
        correct += int((ox.argmax(1) == y.numpy()).sum())
        n += len(y)
    return max_diff, agree / n, correct / n


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    print(f"torch {torch.__version__}  onnx {onnx.__version__}  onnxruntime {ort.__version__}  "
          f"providers {ort.get_available_providers()}")
    loader = test_loader()
    res, fns = {}, {}
    for name in ("baseline", "distilled"):
        model = load_lab7(name)
        path = os.path.join(RESULTS, f"{name}.onnx")
        export(model, path)
        sess = ort_session(path)
        max_diff, agree, onnx_acc = compare(model, sess, loader)
        ok = max_diff < TOL
        res[name] = dict(onnx_file=os.path.basename(path), onnx_bytes=os.path.getsize(path),
                         torch_acc=evaluate(model, loader), onnx_acc=onnx_acc,
                         max_abs_diff=max_diff, argmax_agreement=agree, within_tol=ok)
        print(f"\n{name}: exported {path} ({os.path.getsize(path) / 1024:.1f} KB), onnx.checker OK")
        print(f"  max |torch - onnx| over 10,000 test images = {max_diff:.2e}  -> "
              f"{'PASS' if ok else 'FAIL'} (tolerance {TOL})")
        print(f"  argmax agreement {agree:.4f}, accuracy torch {res[name]['torch_acc']:.4f} / onnx {onnx_acc:.4f}")
        fns[f"{name} torch"] = model
        fns[f"{name} onnxruntime"] = (lambda s: (lambda x: s.run(None, {"input": x.numpy()})[0]))(sess)

    # extra: ONNX Runtime dynamic int8 quantization of the baseline
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        qpath = os.path.join(RESULTS, "baseline_int8_dynamic.onnx")
        quantize_dynamic(os.path.join(RESULTS, "baseline.onnx"), qpath, weight_type=QuantType.QInt8)
        qsess = ort_session(qpath)
        correct = n = 0
        for x, y in loader:
            correct += int((qsess.run(None, {"input": x.numpy()})[0].argmax(1) == y.numpy()).sum())
            n += len(y)
        res["baseline_ort_int8"] = dict(onnx_bytes=os.path.getsize(qpath), onnx_acc=correct / n)
        fns["baseline onnxruntime int8"] = (lambda s: (lambda x: s.run(None, {"input": x.numpy()})[0]))(qsess)
        print(f"\nextra: ORT dynamic int8 baseline: {os.path.getsize(qpath) / 1024:.1f} KB, acc {correct / n:.4f}")
    except Exception as e:   # optional part, do not stop the script
        print(f"\nextra ORT int8 quantization skipped: {type(e).__name__}: {e}")

    print("\nmeasuring latency (5 rounds, models in turn)...")
    lat = interleaved_latency(fns)
    res["latency"] = lat
    with open(os.path.join(RESULTS, "onnx.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n{'runtime':28s} {'b1 ms (range)':>24} {'b128 ms (range)':>24}")
    for k, r in lat.items():
        print(f"{k:28s} {r['b1']:8.3f} ({r['b1_min']:.3f}-{r['b1_max']:.3f}) "
              f"{r['b128']:9.2f} ({r['b128_min']:.2f}-{r['b128_max']:.2f})")
    print("saved baseline.onnx, distilled.onnx, onnx.json")
