"""Part 5: combine Lab 7 pruning / distillation with quantization and compare every variant
in one table (accuracy, size, latency), then plot accuracy vs latency and vs size.

pruned    = Lab 7 structured pruning, 50% of the filters removed and the net rebuilt smaller
            (the pruning that gave a real speed-up; unstructured 90% kept the dense size and latency)
distilled = Lab 7 SmallCNN student trained with distillation (T=4, alpha=0.5)
quant     = PyTorch post-training quantization, dynamic (Linear only) or static (all layers, 500 calib images)
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (RESULTS, pick_backend, load_lab7, dynamic_quant, static_quant, calibration_loader,
                    test_loader, evaluate, size_bytes, count_params, interleaved_latency)

if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    backend = pick_backend()
    loader = test_loader()
    calib = calibration_loader(500, "random")

    base, pruned, dist = load_lab7("baseline"), load_lab7("pruned"), load_lab7("distilled")
    variants = {
        "baseline (fp32)": base,
        "pruned (fp32)": pruned,
        "distilled (fp32)": dist,
        "dynamic quant": dynamic_quant(base),
        "static quant": static_quant(base, backend, calib),
        "pruned + static quant": static_quant(pruned, backend, calib),
        "distilled + static quant": static_quant(dist, backend, calib),
        "pruned + dynamic quant": dynamic_quant(pruned),         # extra rows
        "distilled + dynamic quant": dynamic_quant(dist),
    }
    params = {"baseline": count_params(base), "pruned": count_params(pruned), "distilled": count_params(dist)}

    print("\nmeasuring latency (5 rounds, all variants in turn, this takes a few minutes)...")
    lat = interleaved_latency(variants)

    rows = []
    for name, m in variants.items():
        fam = name.split()[0] if name.split()[0] in params else "baseline"
        rows.append(dict(variant=name, params=params[fam], test_acc=round(evaluate(m, loader), 4),
                         size_kb=round(size_bytes(m) / 1024, 1), **lat[name]))
    with open(os.path.join(RESULTS, "variants.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    b = rows[0]
    print(f"\nbackend {backend}")
    print(f"{'variant':28s} {'params':>8} {'acc':>7} {'size KB':>8} {'x smaller':>9} "
          f"{'b1 ms':>7} {'b128 ms':>8} {'b128 speed-up':>13}")
    for r in rows:
        print(f"{r['variant']:28s} {r['params']:8,} {r['test_acc']:7.4f} {r['size_kb']:8.1f} "
              f"{b['size_kb'] / r['size_kb']:9.1f} {r['b1']:7.3f} {r['b128']:8.2f} {b['b128'] / r['b128']:13.2f}")

    # ---- plots: accuracy vs latency (batch 1 and 128) and accuracy vs size
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for i, (key, label) in enumerate((("b1", "latency batch 1 (ms)"), ("b128", "latency batch 128 (ms)"),
                                      ("size_kb", "size (KB, log)"))):
        for j, r in enumerate(rows):
            ax[i].scatter(r[key], r["test_acc"], color=f"C{j}", s=50)
            ax[i].annotate(r["variant"], (r[key], r["test_acc"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
            if key != "size_kb":
                ax[i].plot([r[key + "_min"], r[key + "_max"]], [r["test_acc"]] * 2, color=f"C{j}", lw=1, alpha=0.5)
        ax[i].set_xlabel(label)
        ax[i].set_ylabel("test accuracy")
        ax[i].grid(alpha=0.3)
    ax[2].set_xscale("log")
    ax[0].set_title("Accuracy vs latency, batch 1 (bar = min-max of 5 rounds)")
    ax[1].set_title("Accuracy vs latency, batch 128")
    ax[2].set_title("Accuracy vs model size")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "variants.png"), dpi=150)
    print("saved variants.csv and variants.png")
