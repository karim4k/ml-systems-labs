"""Part 2: magnitude pruning of the baseline.
   (a) unstructured, global threshold   (b) unstructured, per layer   (c) structured, whole conv filters by L2 norm.
   Every pruned model starts from the trained baseline and is fine-tuned for 3 epochs (masks fixed)."""
import csv
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (RESULTS, DEVICE, BigCNN, set_seed, get_loaders, train_epoch, evaluate,
                    prunable, count_params, count_nonzero, apply_masks, reseed_loader)

SPARSITIES = [0, 0.25, 0.5, 0.75, 0.9, 0.95]
FILTER_FRACS = [0.10, 0.25, 0.50]
FT_EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
LR_FT = 1e-3


def load_baseline():
    m = BigCNN().to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(RESULTS, "baseline.pt"), map_location=DEVICE))
    return m


def global_masks(model, s):
    """One threshold for all layers: the s-quantile of |w| over every prunable weight."""
    w = prunable(model)
    if s == 0:
        return {n: torch.ones_like(p) for n, p in w.items()}
    all_abs = torch.cat([p.detach().abs().flatten() for p in w.values()])
    k = int(s * all_abs.numel())
    thr = all_abs.kthvalue(k).values
    return {n: (p.detach().abs() > thr).float() for n, p in w.items()}


def layer_masks(model, s):
    """Same sparsity s inside every layer: each layer gets its own threshold."""
    masks = {}
    for n, p in prunable(model).items():
        if s == 0:
            masks[n] = torch.ones_like(p)
            continue
        k = int(s * p.numel())
        thr = p.detach().abs().flatten().kthvalue(k).values
        masks[n] = (p.detach().abs() > thr).float()
    return masks


def weight_sparsity(model):
    w = prunable(model)
    zeros = sum(int((p == 0).sum()) for p in w.values())
    return zeros / sum(p.numel() for p in w.values())


def per_layer_sparsity(model):
    return {n: round(float((p == 0).float().mean()), 3) for n, p in prunable(model).items()}


def finetune(model, masks, train_dl):
    reseed_loader(train_dl)          # same batch order for every pruned model
    opt = torch.optim.Adam(model.parameters(), lr=LR_FT)
    for _ in range(FT_EPOCHS):
        train_epoch(model, train_dl, opt, masks=masks)


@torch.no_grad()
def structured_prune(model, frac):
    """Remove the frac lowest-L2-norm filters from every conv layer and REBUILD a smaller dense network."""
    def keep_idx(conv):
        norms = conv.weight.flatten(1).norm(dim=1)           # one L2 norm per output filter
        n_keep = conv.out_channels - int(round(frac * conv.out_channels))
        return norms.topk(n_keep).indices.sort().values

    k1, k2, k3 = keep_idx(model.conv1), keep_idx(model.conv2), keep_idx(model.conv3)
    new = BigCNN(c1=len(k1), c2=len(k2), c3=len(k3), hidden=model.fc1.out_features).to(DEVICE)
    new.conv1.weight.copy_(model.conv1.weight[k1]);            new.conv1.bias.copy_(model.conv1.bias[k1])
    new.conv2.weight.copy_(model.conv2.weight[k2][:, k1]);     new.conv2.bias.copy_(model.conv2.bias[k2])
    new.conv3.weight.copy_(model.conv3.weight[k3][:, k2]);     new.conv3.bias.copy_(model.conv3.bias[k3])
    # fc1 input is conv3 output flattened as channel*49 + position: keep the columns of kept channels
    cols = (k3[:, None] * 49 + torch.arange(49, device=k3.device)[None, :]).flatten()
    new.fc1.weight.copy_(model.fc1.weight[:, cols]);           new.fc1.bias.copy_(model.fc1.bias)
    new.fc2.load_state_dict(model.fc2.state_dict())
    return new


if __name__ == "__main__":
    set_seed()
    train_dl, val_dl, test_dl = get_loaders()
    base = load_baseline()
    base_params = count_params(base)
    print(f"baseline test acc {evaluate(base, test_dl):.4f}, fine-tune epochs = {FT_EPOCHS}")
    rows = []

    for method, make in [("global", global_masks), ("layerwise", layer_masks)]:
        for s in SPARSITIES:
            set_seed()
            m = load_baseline()
            masks = make(m, s)
            apply_masks(m, masks)
            acc_before = evaluate(m, test_dl)
            t0 = time.perf_counter()
            finetune(m, masks, train_dl)
            ft_time = round(time.perf_counter() - t0, 1)
            acc_after = evaluate(m, test_dl)
            row = dict(method=method, target=s, weight_sparsity=round(weight_sparsity(m), 4),
                       params=count_params(m), nonzero=count_nonzero(m),
                       acc_before_ft=acc_before, acc_after_ft=acc_after, ft_time_s=ft_time)
            rows.append(row)
            print(row, "\n   per layer:", per_layer_sparsity(m))
            if s == 0.9:
                torch.save(m.state_dict(), os.path.join(RESULTS, f"{method}_s90.pt"))

    for frac in FILTER_FRACS:
        set_seed()
        m = structured_prune(load_baseline(), frac)
        acc_before = evaluate(m, test_dl)
        t0 = time.perf_counter()
        finetune(m, None, train_dl)
        ft_time = round(time.perf_counter() - t0, 1)
        acc_after = evaluate(m, test_dl)
        p = count_params(m)
        row = dict(method="structured", target=frac, weight_sparsity=round(1 - p / base_params, 4),
                   params=p, nonzero=count_nonzero(m), acc_before_ft=acc_before, acc_after_ft=acc_after, ft_time_s=ft_time)
        rows.append(row)
        print(row, f"  channels: {m.conv1.out_channels}/{m.conv2.out_channels}/{m.conv3.out_channels}")
        torch.save(m.state_dict(), os.path.join(RESULTS, f"structured_{int(frac*100)}.pt"))

    with open(os.path.join(RESULTS, "pruning.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # ---- plot: accuracy vs sparsity
    fig, ax = plt.subplots(figsize=(7, 4.5))
    style = {"global": ("tab:blue", "o"), "layerwise": ("tab:orange", "s"), "structured": ("tab:green", "^")}
    for method, (c, mk) in style.items():
        r = [x for x in rows if x["method"] == method]
        xs = [x["weight_sparsity"] for x in r]
        ax.plot(xs, [x["acc_after_ft"] for x in r], color=c, marker=mk, label=f"{method} (after fine-tune)")
        ax.plot(xs, [x["acc_before_ft"] for x in r], color=c, marker=mk, ls="--", alpha=0.5,
                label=f"{method} (before fine-tune)")
    ax.set_xlabel("fraction of weights removed (structured: real parameter reduction)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Fashion-MNIST: accuracy vs sparsity")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "sparsity_curves.png"), dpi=150)
    print("saved pruning.csv and sparsity_curves.png")
