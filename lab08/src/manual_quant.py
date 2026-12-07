"""Part 1: quantize weight tensors by hand (symmetric, zero-point 0) at 8, 4 and 2 bits,
per-tensor vs per-channel scaling, and measure the reconstruction error (MSE).

For b bits, symmetric: qmax = 2^(b-1) - 1  (127 for 8 bits, 7 for 4 bits, 1 for 2 bits)
    scale = max|W| / qmax          (per-tensor: one scale; per-channel: one scale per output channel)
    q     = clamp(round(W / scale), -qmax, qmax)      (integers)
    W_hat = q * scale                                 (back to float)
    MSE   = mean((W - W_hat)^2)
"""
import copy
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import RESULTS, load_lab7, test_loader, evaluate

BITS = [8, 4, 2]
MAIN = "conv2.weight"   # the tensor shown step by step


def quantize(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:   # one scale per output channel (dim 0), max over all the other dims
        amax = w.abs().amax(dim=tuple(range(1, w.dim())), keepdim=True)
    else:
        amax = w.abs().max()
    scale = (amax / qmax).clamp(min=1e-12)
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    w_hat = q.float() * scale
    return q, scale, w_hat


def stats(w, bits, per_channel):
    q, scale, w_hat = quantize(w, bits, per_channel)
    mse = torch.mean((w - w_hat) ** 2).item()
    sqnr = 10 * math.log10(torch.mean(w ** 2).item() / mse)      # signal-to-quantization-noise ratio
    n_scales = scale.numel()
    return dict(bits=bits, scheme="per-channel" if per_channel else "per-tensor",
                mse=mse, sqnr_db=round(sqnr, 2),
                max_abs_err=(w - w_hat).abs().max().item(),
                frac_zero=round((q == 0).float().mean().item(), 4),
                levels_used=int(torch.unique(q).numel()),
                n_scales=n_scales,
                packed_bytes=math.ceil(w.numel() * bits / 8) + 4 * n_scales,   # ints + float32 scales
                fp32_bytes=4 * w.numel())


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    model = load_lab7("baseline")
    weights = {n: p.detach().clone() for n, p in model.named_parameters() if n.endswith("weight")}

    # ---- step-by-step example on the main tensor
    w = weights[MAIN]
    print(f"Tensor {MAIN}: shape {tuple(w.shape)}, {w.numel():,} values, max|W| = {w.abs().max():.6f}")
    print("\nWorked example, 8-bit per-tensor, first 6 values of output channel 0:")
    q, scale, w_hat = quantize(w, 8, False)
    print(f"  scale = max|W| / 127 = {w.abs().max():.6f} / 127 = {scale.item():.8f}, zero-point = 0")
    print(f"  {'W':>11} {'W/scale':>9} {'q (int8)':>9} {'W_hat':>11} {'error':>11}")
    for a, b, c in zip(w.flatten()[:6], q.flatten()[:6], w_hat.flatten()[:6]):
        print(f"  {a.item():11.6f} {a.item() / scale.item():9.3f} {b.item():9d} {c.item():11.6f} {a.item() - c.item():11.2e}")

    # ---- all tensors, all bit widths, both schemes
    rows = []
    for name, w in weights.items():
        for bits in BITS:
            for pc in (False, True):
                r = dict(tensor=name, shape="x".join(map(str, w.shape)), **stats(w, bits, pc))
                rows.append(r)
    with open(os.path.join(RESULTS, "manual_quant.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)

    print(f"\nReconstruction error for {MAIN}:")
    print(f"  {'bits':>4} {'scheme':12} {'MSE':>10} {'SQNR dB':>8} {'max err':>9} {'% zero':>7} {'levels':>6} {'bytes':>8}")
    for r in rows:
        if r["tensor"] == MAIN:
            print(f"  {r['bits']:>4} {r['scheme']:12} {r['mse']:10.3e} {r['sqnr_db']:8.2f} {r['max_abs_err']:9.2e} "
                  f"{100 * r['frac_zero']:6.1f}% {r['levels_used']:>6} {r['packed_bytes']:>8,}")
    print(f"  fp32 bytes: {4 * weights[MAIN].numel():,}")

    print("\nMSE for every weight tensor (per-tensor / per-channel):")
    for name in weights:
        cells = []
        for bits in BITS:
            pt = next(r for r in rows if r["tensor"] == name and r["bits"] == bits and r["scheme"] == "per-tensor")
            pc = next(r for r in rows if r["tensor"] == name and r["bits"] == bits and r["scheme"] == "per-channel")
            cells.append(f"{bits}b {pt['mse']:.2e}/{pc['mse']:.2e} (x{pt['mse'] / pc['mse']:.1f})")
        print(f"  {name:12s} " + "   ".join(cells))

    # ---- effect on the whole network: replace ALL conv/linear weights by W_hat (weight-only quantization)
    print("\nTest accuracy with every weight tensor quantized and reconstructed (activations stay float):")
    loader = test_loader()
    acc = {"fp32": evaluate(model, loader)}
    print(f"  fp32: {acc['fp32']:.4f}")
    for bits in BITS:
        for pc in (False, True):
            m = copy.deepcopy(model)
            with torch.no_grad():
                for n, p in m.named_parameters():
                    if n.endswith("weight"):
                        p.copy_(quantize(p, bits, pc)[2])
            key = f"{bits}-bit {'per-channel' if pc else 'per-tensor'}"
            acc[key] = evaluate(m, loader)
            print(f"  {key:22s} {acc[key]:.4f}")
    with open(os.path.join(RESULTS, "manual_quant_accuracy.json"), "w") as f:
        json.dump(acc, f, indent=2)

    # ---- plots
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in weights:
        for pc, ls in ((False, "-"), (True, "--")):
            ys = [next(r["mse"] for r in rows if r["tensor"] == name and r["bits"] == b and
                       r["scheme"] == ("per-channel" if pc else "per-tensor")) for b in BITS]
            ax[0].plot(BITS, ys, ls, marker="o", label=f"{name} {'per-ch' if pc else 'per-t'}")
    ax[0].set_yscale("log")
    ax[0].set_xticks(BITS)
    ax[0].set_xlabel("bits")
    ax[0].set_ylabel("MSE (log)")
    ax[0].set_title("Quantization error vs bit width (solid per-tensor, dashed per-channel)")
    ax[0].legend(fontsize=7)

    w = weights[MAIN].flatten()
    ax[1].hist(w.numpy(), bins=200, color="grey")
    _, s4, _ = quantize(weights[MAIN], 4, False)
    for k in range(-7, 8):
        ax[1].axvline(k * s4.item(), color="C3", lw=0.6)
    ax[1].set_title(f"{MAIN} weights with the 4-bit per-tensor grid (15 levels)")
    ax[1].set_xlabel("weight value")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "manual_quant.png"), dpi=150)
    print("\nsaved manual_quant.csv, manual_quant_accuracy.json, manual_quant.png")
