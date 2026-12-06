"""Part 3: on-disk size (dense vs sparse formats) and CPU latency of dense, pruned and structured models."""
import csv
import gzip
import io
import os
import statistics
import time

import warnings

import torch
import torch.nn as nn

warnings.filterwarnings("ignore", category=UserWarning)  # "sparse CSR is beta" warnings

from common import RESULTS, BigCNN, latency_ms, count_params, count_nonzero, count_macs
from prune import global_masks, SPARSITIES

CPU = torch.device("cpu")


def load(path, **kw):
    m = BigCNN(**kw)
    m.load_state_dict(torch.load(os.path.join(RESULTS, path), map_location=CPU))
    return m.eval()


def nbytes(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getbuffer().nbytes


def sizes(model):
    """Bytes for: dense float32 state_dict, the same gzip-compressed, and a CSR sparse state_dict
    (int64 indices, PyTorch default) and CSR with int32 indices."""
    sd = model.state_dict()
    dense = nbytes(sd)
    gz = len(gzip.compress(io.BytesIO(_raw(sd)).getvalue()))
    csr64, csr32 = {}, {}
    for k, v in sd.items():
        if k.endswith("weight"):
            s = v.reshape(v.shape[0], -1).to_sparse_csr()
            csr64[k] = s
            csr32[k] = torch.sparse_csr_tensor(s.crow_indices().int(), s.col_indices().int(), s.values(), s.shape)
        else:
            csr64[k] = csr32[k] = v
    return dense, gz, nbytes(csr64), nbytes(csr32)


def _raw(sd):
    buf = io.BytesIO()
    torch.save(sd, buf)
    return buf.getvalue()


class SparseFC1(nn.Module):
    """Same network, but fc1 (90% of the weights) runs as a CSR sparse matrix multiply."""

    def __init__(self, dense):
        super().__init__()
        self.m = dense
        self.w = dense.fc1.weight.detach().to_sparse_csr()
        self.b = dense.fc1.bias.detach()

    def forward(self, x):
        m, F = self.m, torch.nn.functional
        x = F.max_pool2d(F.relu(m.conv1(x)), 2)
        x = F.max_pool2d(F.relu(m.conv2(x)), 2)
        x = torch.flatten(F.relu(m.conv3(x)), 1)
        x = F.relu(torch.sparse.mm(self.w, x.t()).t() + self.b)
        return m.fc2(x)


@torch.no_grad()
def time_fn(fn, repeats):
    for _ in range(10):
        fn()
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return statistics.median(t)


if __name__ == "__main__":
    print(f"torch threads: {torch.get_num_threads()}")
    base = load("baseline.pt")

    # ---- 1. on-disk size vs sparsity (global magnitude masks on the baseline weights)
    size_rows = []
    for s in SPARSITIES + [0.99]:
        m = load("baseline.pt")
        masks = global_masks(m, s)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n in masks:
                    p.mul_(masks[n])
        d, gz, c64, c32 = sizes(m)
        size_rows.append(dict(sparsity=s, nonzero=count_nonzero(m), dense_KB=round(d / 1024, 1),
                              dense_gzip_KB=round(gz / 1024, 1), csr_int64_KB=round(c64 / 1024, 1),
                              csr_int32_KB=round(c32 / 1024, 1)))
        print(size_rows[-1])
    with open(os.path.join(RESULTS, "size_vs_sparsity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=size_rows[0].keys())
        w.writeheader()
        w.writerows(size_rows)

    # ---- 2. end-to-end latency of the real models
    models = {
        "baseline (dense)": base,
        "global 90% (dense kernels, zeros kept)": load("global_s90.pt"),
        "global 90% (fc1 as CSR sparse)": SparseFC1(load("global_s90.pt")),
        "layerwise 90% (dense kernels)": load("layerwise_s90.pt"),
    }
    for frac, ch in [(10, (29, 58, 115)), (25, (24, 48, 96)), (50, (16, 32, 64))]:
        models[f"structured {frac}% filters (rebuilt smaller)"] = load(f"structured_{frac}.pt", c1=ch[0], c2=ch[1], c3=ch[2])

    # Latency is noisy (turbo boost, background apps), so models are measured in turns,
    # ROUNDS times, and we keep the median of the round medians plus the spread (min-max).
    ROUNDS = 5
    lat = {name: {"b1": [], "b128": []} for name in models}
    for r in range(ROUNDS):
        for name, m in models.items():
            lat[name]["b1"].append(latency_ms(m, batch=1, repeats=100))
            lat[name]["b128"].append(latency_ms(m, batch=128, repeats=20))
        print(f"latency round {r + 1}/{ROUNDS} done")

    lat_rows = []
    for name, m in models.items():
        inner = m.m if isinstance(m, SparseFC1) else m
        macs, nz_macs = count_macs(inner)
        d = sizes(inner)
        b1, b128 = lat[name]["b1"], lat[name]["b128"]
        row = dict(model=name, params=count_params(inner), nonzero=count_nonzero(inner),
                   macs=macs, nonzero_macs=nz_macs, dense_KB=round(d[0] / 1024, 1),
                   csr_int32_KB=round(d[3] / 1024, 1),
                   lat_b1_ms=round(statistics.median(b1), 4),
                   lat_b1_range=f"{min(b1):.3f}-{max(b1):.3f}",
                   lat_b128_ms=round(statistics.median(b128), 3),
                   lat_b128_range=f"{min(b128):.2f}-{max(b128):.2f}")
        lat_rows.append(row)
        print(row)
    with open(os.path.join(RESULTS, "latency.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=lat_rows[0].keys())
        w.writeheader()
        w.writerows(lat_rows)

    # ---- 3. micro-benchmark: fc1 alone (144 x 6272), dense matmul vs CSR sparse matmul
    print("\nfc1 micro-benchmark (ms, median)")
    W = base.fc1.weight.detach()
    micro = []
    for s in [0, 0.5, 0.75, 0.9, 0.95, 0.99]:
        thr = W.abs().flatten().kthvalue(max(1, int(s * W.numel()))).values if s else -1
        Ws = W * (W.abs() > thr)
        Wcsr = Ws.to_sparse_csr()
        for b in (1, 128):
            x = torch.randn(6272, b)
            t_dense = time_fn(lambda: Ws @ x, 200)
            t_sparse = time_fn(lambda: torch.sparse.mm(Wcsr, x), 200)
            micro.append(dict(sparsity=s, batch=b, dense_ms=round(t_dense, 4), csr_ms=round(t_sparse, 4),
                              speedup=round(t_dense / t_sparse, 2)))
            print(micro[-1])
    with open(os.path.join(RESULTS, "fc1_microbench.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=micro[0].keys())
        w.writeheader()
        w.writerows(micro)
    print("saved size_vs_sparsity.csv, latency.csv, fc1_microbench.csv")
