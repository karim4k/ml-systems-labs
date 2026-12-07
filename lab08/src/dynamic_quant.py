"""Part 2: post-training dynamic quantization of the Lab 7 baseline.
Measures accuracy, size and CPU latency, and records the quantization backend."""
import json
import os

from common import (RESULTS, pick_backend, load_lab7, dynamic_quant, test_loader, evaluate,
                    size_bytes, interleaved_latency)

if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    backend = pick_backend()
    loader = test_loader()

    fp32 = load_lab7("baseline")
    dq = dynamic_quant(fp32)
    print("\nquantized model:\n", dq)

    print("\nmeasuring latency (5 rounds, models in turn)...")
    lat = interleaved_latency({"fp32": fp32, "dynamic": dq})
    res = {"backend": backend}
    for name, m in (("fp32", fp32), ("dynamic", dq)):
        res[name] = dict(test_acc=evaluate(m, loader), size_bytes=size_bytes(m), **lat[name])

    with open(os.path.join(RESULTS, "dynamic_quant.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n{'model':10s} {'test acc':>8} {'size KB':>9} {'b1 ms (range)':>22} {'b128 ms (range)':>24}")
    for name in ("fp32", "dynamic"):
        r = res[name]
        print(f"{name:10s} {r['test_acc']:8.4f} {r['size_bytes'] / 1024:9.1f} "
              f"{r['b1']:7.3f} ({r['b1_min']:.3f}-{r['b1_max']:.3f}) {r['b128']:8.2f} ({r['b128_min']:.2f}-{r['b128_max']:.2f})")
    print(f"size ratio {res['fp32']['size_bytes'] / res['dynamic']['size_bytes']:.2f}x, "
          f"speed-up b1 {res['fp32']['b1'] / res['dynamic']['b1']:.2f}x, "
          f"b128 {res['fp32']['b128'] / res['dynamic']['b128']:.2f}x")
    print("saved dynamic_quant.json")
