import json
import os
import sys
import time

import torch

from common import (RESULTS, DEVICE, BigCNN, set_seed, get_loaders, train_epoch, evaluate,
                    count_params, count_macs, dense_size_bytes, latency_ms)

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 5

if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    set_seed()
    train_dl, val_dl, test_dl = get_loaders()
    model = BigCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"device={DEVICE}  params={count_params(model):,}  epochs={EPOCHS}")

    t0 = time.perf_counter()
    for ep in range(1, EPOCHS + 1):
        loss = train_epoch(model, train_dl, opt)
        print(f"epoch {ep}: train loss {loss:.4f}  val acc {evaluate(model, val_dl):.4f}  "
              f"({time.perf_counter() - t0:.0f}s so far)")
    train_time = time.perf_counter() - t0

    torch.save(model.state_dict(), os.path.join(RESULTS, "baseline.pt"))
    macs, _ = count_macs(model)
    res = {
        "model": "baseline (BigCNN)",
        "test_acc": evaluate(model, test_dl),
        "params": count_params(model),
        "size_bytes": os.path.getsize(os.path.join(RESULTS, "baseline.pt")),
        "macs": macs,
        "train_time_s": round(train_time, 1),
        "epochs": EPOCHS,
        "latency_b1_ms": latency_ms(model, batch=1, repeats=100),
        "latency_b128_ms": latency_ms(model, batch=128, repeats=20),
    }
    with open(os.path.join(RESULTS, "baseline.json"), "w") as f:
        json.dump(res, f, indent=2)
    for k, v in res.items():
        print(f"{k:16s} {v}")