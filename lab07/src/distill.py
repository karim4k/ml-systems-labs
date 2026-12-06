"""Part 4: knowledge distillation. Teacher = trained baseline (BigCNN). Student = SmallCNN (~106k params).
   Student is trained twice with identical settings: plain (labels only) and distilled (labels + teacher)."""
import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from common import (RESULTS, DEVICE, BigCNN, SmallCNN, set_seed, get_loaders, train_epoch, evaluate,
                    count_params, count_macs, latency_ms, reseed_loader)

T = 4.0
ALPHA = 0.5
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def make_kd_loss(teacher):
    teacher.eval()

    def kd_loss(student_logits, y, x):
        with torch.no_grad():
            t_logits = teacher(x)
        ce = F.cross_entropy(student_logits, y)
        # KL between softened distributions. F.kl_div(log q_student, p_teacher) = KL(p_teacher || q_student),
        # the standard Hinton et al. form; T^2 keeps the soft-target gradients on the same scale as CE.
        kl = F.kl_div(F.log_softmax(student_logits / T, dim=1), F.softmax(t_logits / T, dim=1),
                      reduction="batchmean")
        return ALPHA * ce + (1 - ALPHA) * T * T * kl

    return kd_loss


def train_student(name, loss_fn, train_dl, val_dl, test_dl):
    set_seed()                       # same init and same batch order for both students
    reseed_loader(train_dl)
    model = SmallCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    curve = []
    t0 = time.perf_counter()
    for ep in range(1, EPOCHS + 1):
        loss = train_epoch(model, train_dl, opt, loss_fn=loss_fn)
        va = evaluate(model, val_dl)
        curve.append(va)
        print(f"[{name}] epoch {ep}: loss {loss:.4f}  val acc {va:.4f}")
    train_time = time.perf_counter() - t0
    path = os.path.join(RESULTS, f"student_{name}.pt")
    torch.save(model.state_dict(), path)
    return model, curve, dict(model=f"student ({name})", test_acc=evaluate(model, test_dl),
                              params=count_params(model), size_bytes=os.path.getsize(path),
                              macs=count_macs(model)[0], train_time_s=round(train_time, 1), epochs=EPOCHS)


if __name__ == "__main__":
    train_dl, val_dl, test_dl = get_loaders()
    teacher = BigCNN().to(DEVICE)
    teacher.load_state_dict(torch.load(os.path.join(RESULTS, "baseline.pt"), map_location=DEVICE))
    print(f"teacher test acc {evaluate(teacher, test_dl):.4f}   T={T} alpha={ALPHA} epochs={EPOCHS}")

    plain, curve_p, res_p = train_student("plain", None, train_dl, val_dl, test_dl)
    kd, curve_k, res_k = train_student("distilled", make_kd_loss(teacher), train_dl, val_dl, test_dl)

    # latency measured in turns (3 rounds) because laptop timings are noisy
    lat = {"plain": [], "distilled": [], "teacher": []}
    for _ in range(3):
        for k, m in [("plain", plain), ("distilled", kd), ("teacher", teacher)]:
            lat[k].append((latency_ms(m, 1, 100), latency_ms(m, 128, 20)))
    for k, r in [("plain", res_p), ("distilled", res_k)]:
        r["latency_b1_ms"] = round(sorted(x[0] for x in lat[k])[1], 4)
        r["latency_b128_ms"] = round(sorted(x[1] for x in lat[k])[1], 3)
    res_t = dict(model="teacher (baseline)", test_acc=evaluate(teacher, test_dl), params=count_params(teacher),
                 size_bytes=os.path.getsize(os.path.join(RESULTS, "baseline.pt")), macs=count_macs(teacher)[0],
                 latency_b1_ms=round(sorted(x[0] for x in lat["teacher"])[1], 4),
                 latency_b128_ms=round(sorted(x[1] for x in lat["teacher"])[1], 3))

    rows = [res_t, res_p, res_k]
    with open(os.path.join(RESULTS, "distillation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res_p.keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in res_p})
    with open(os.path.join(RESULTS, "distill_curves.json"), "w") as f:
        json.dump({"plain": curve_p, "distilled": curve_k}, f)

    plt.figure(figsize=(6, 4))
    ep = range(1, EPOCHS + 1)
    plt.plot(ep, curve_p, marker="o", label="student, plain (labels only)")
    plt.plot(ep, curve_k, marker="s", label=f"student, distilled (T={T:g}, alpha={ALPHA})")
    plt.axhline(res_t["test_acc"], color="gray", ls="--", label="teacher test acc")
    plt.xlabel("epoch"); plt.ylabel("validation accuracy"); plt.grid(alpha=0.3); plt.legend(fontsize=8)
    plt.title("Distilled vs plain student"); plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "distill_curves.png"), dpi=150)

    for r in rows:
        print(r)
    print("saved distillation.csv and distill_curves.png")
