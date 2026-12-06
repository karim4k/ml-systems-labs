"""Part 5: one comparison table organised by the Ch. 9 efficiency pillars (data, model, compute, energy).
   Reads the CSV/JSON files written by Parts 1-4. Writes results/summary_table.md and summary_table.csv."""
import csv
import json
import os

from common import RESULTS

POWER_W = 15.0        # ASSUMPTION: typical laptop CPU package power under load. No power meter was used.
PJ_PER_MAC = 4.6      # ASSUMPTION (from memory, unverified): ~45 nm fp32 multiply + add, compute only, no memory traffic.
TRAIN_SAMPLES = 55000


def read_csv(name):
    with open(os.path.join(RESULTS, name)) as f:
        return list(csv.DictReader(f))


base = json.load(open(os.path.join(RESULTS, "baseline.json")))
prune = read_csv("pruning.csv")
lat = {r["model"]: r for r in read_csv("latency.csv")}
dist = {r["model"]: r for r in read_csv("distillation.csv")}


def prow(method, target):
    return next(r for r in prune if r["method"] == method and abs(float(r["target"]) - target) < 1e-9)


def lrow(prefix):
    return next(v for k, v in lat.items() if k.startswith(prefix))


B = base["epochs"]
cols = {}
lb = lrow("baseline")
cols["Baseline"] = dict(acc=base["test_acc"], epochs=B, train_s=base["train_time_s"], teacher=False,
                        params=base["params"], nonzero=base["params"], dense_KB=float(lb["dense_KB"]),
                        sparse_KB=float(lb["csr_int32_KB"]), macs=int(lb["macs"]), nz_macs=int(lb["nonzero_macs"]),
                        b1=float(lb["lat_b1_ms"]), b128=float(lb["lat_b128_ms"]))
for label, method, target, lprefix in [("Global 90%", "global", 0.9, "global 90% (dense"),
                                        ("Layer-wise 90%", "layerwise", 0.9, "layerwise 90%"),
                                        ("Structured 50%", "structured", 0.5, "structured 50%")]:
    p, l = prow(method, target), lrow(lprefix)
    cols[label] = dict(acc=float(p["acc_after_ft"]), epochs=f"{B}+{3}", train_s=base["train_time_s"] + float(p["ft_time_s"]),
                       teacher=False, params=int(l["params"]), nonzero=int(l["nonzero"]),
                       dense_KB=float(l["dense_KB"]), sparse_KB=float(l["csr_int32_KB"]), macs=int(l["macs"]),
                       nz_macs=int(l["nonzero_macs"]), b1=float(l["lat_b1_ms"]), b128=float(l["lat_b128_ms"]))
for label, key in [("Student plain", "student (plain)"), ("Student distilled", "student (distilled)")]:
    d = dist[key]
    cols[label] = dict(acc=float(d["test_acc"]), epochs=int(d["epochs"]), train_s=float(d["train_time_s"]),
                       teacher=(key == "student (distilled)"), params=int(d["params"]), nonzero=int(d["params"]),
                       dense_KB=round(int(d["size_bytes"]) / 1024, 1), sparse_KB=None, macs=int(d["macs"]),
                       nz_macs=int(d["macs"]), b1=float(d["latency_b1_ms"]), b128=float(d["latency_b128_ms"]))

rows = [
    ("Data", "Training images x epochs", lambda c: f"{TRAIN_SAMPLES:,} x {c['epochs']}"),
    ("Data", "Extra signal used", lambda c: "teacher soft labels" if c["teacher"] else "hard labels only"),
    ("Model", "Test accuracy", lambda c: f"{c['acc']:.4f}"),
    ("Model", "Parameters (stored)", lambda c: f"{c['params']:,}"),
    ("Model", "Non-zero parameters", lambda c: f"{c['nonzero']:,}"),
    ("Model", "Size dense float32 (KB)", lambda c: f"{c['dense_KB']:.0f}"),
    ("Model", "Size CSR int32 (KB)", lambda c: "n/a" if c["sparse_KB"] is None else f"{c['sparse_KB']:.0f}"),
    ("Compute", "MACs / image (dense kernels)", lambda c: f"{c['macs'] / 1e6:.2f} M"),
    ("Compute", "MACs / image (ideal sparse)", lambda c: f"{c['nz_macs'] / 1e6:.2f} M"),
    ("Compute", "Latency batch 1 (ms)", lambda c: f"{c['b1']:.3f}"),
    ("Compute", "Latency batch 128 (ms)", lambda c: f"{c['b128']:.2f}"),
    ("Compute", "Total training time (s)", lambda c: f"{c['train_s']:.0f}"),
    ("Energy", f"Est. energy / image, measured time x {POWER_W:g} W (mJ)",
     lambda c: f"{c['b128'] / 128 * POWER_W:.3f}"),
    ("Energy", f"Est. compute energy / image, nonzero MACs x {PJ_PER_MAC} pJ (uJ)",
     lambda c: f"{c['nz_macs'] * PJ_PER_MAC / 1e6:.1f}"),
    ("Energy", f"Est. training energy, time x {POWER_W:g} W (kJ)", lambda c: f"{c['train_s'] * POWER_W / 1000:.2f}"),
]

names = list(cols)
lines = ["| Pillar | Metric | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
table = []
for pillar, metric, f in rows:
    vals = [f(cols[n]) for n in names]
    lines.append(f"| {pillar} | {metric} | " + " | ".join(vals) + " |")
    table.append([pillar, metric] + vals)
md = "\n".join(lines)
md += (f"\n\nEnergy rows are estimates, not measurements: {POWER_W:g} W is an assumed CPU power and "
       f"{PJ_PER_MAC} pJ/MAC an assumed per-operation cost that ignores memory traffic.\n")
open(os.path.join(RESULTS, "summary_table.md"), "w").write(md)
with open(os.path.join(RESULTS, "summary_table.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pillar", "metric"] + names)
    w.writerows(table)
print(md)
