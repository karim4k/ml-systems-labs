"""Part 3: post-training static quantization of the Lab 7 baseline, calibrated on 500 random
training images. To show why the calibration set must look like real data, the same model is also
calibrated on 500 images of a single class, 500 images of random noise, 500 all-black images,
and only 10 images."""
import json
import os
import time

from common import (RESULTS, pick_backend, load_lab7, static_quant, calibration_loader, test_loader,
                    evaluate, size_bytes, interleaved_latency)

N_CALIB = 500

if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    backend = pick_backend()
    loader = test_loader()
    fp32 = load_lab7("baseline")
    fp32_acc = evaluate(fp32, loader)
    print(f"fp32 baseline test acc {fp32_acc:.4f}")

    res = {"backend": backend, "n_calib": N_CALIB, "fp32": dict(test_acc=fp32_acc, size_bytes=size_bytes(fp32))}
    models = {}
    for kind in ("random", "one_class", "noise", "blank", "tiny"):
        t0 = time.perf_counter()
        q = static_quant(fp32, backend, calibration_loader(N_CALIB, kind))
        t_cal = time.perf_counter() - t0
        models[kind] = q
        acc = evaluate(q, loader)
        # input quantization parameters chosen from the calibration data
        in_scale, in_zp = float(q.quant.scale), int(q.quant.zero_point)
        res[f"static_{kind}"] = dict(test_acc=acc, size_bytes=size_bytes(q), calib_time_s=round(t_cal, 2),
                                     input_scale=in_scale, input_zero_point=in_zp,
                                     input_range=[round(-in_zp * in_scale, 4), round((255 - in_zp) * in_scale, 4)],
                                     fc2_out_scale=float(q.fc2.scale))
        print(f"calibration '{kind:9s}': acc {acc:.4f} ({acc - fp32_acc:+.4f})  calib {t_cal:.1f}s  "
              f"input scale {in_scale:.5f} zp {in_zp}  -> covers [{res[f'static_{kind}']['input_range'][0]}, "
              f"{res[f'static_{kind}']['input_range'][1]}]")

    print("\nquantized model (random calibration):\n", models["random"])
    print("\nmeasuring latency (5 rounds, models in turn)...")
    lat = interleaved_latency({"fp32": fp32, "static": models["random"]})
    res["fp32"].update(lat["fp32"])
    res["static_random"].update(lat["static"])

    with open(os.path.join(RESULTS, "static_quant.json"), "w") as f:
        json.dump(res, f, indent=2)
    a, b = res["fp32"], res["static_random"]
    print(f"\n{'model':16s} {'test acc':>8} {'size KB':>9} {'b1 ms':>8} {'b128 ms':>9}")
    for name, r in (("fp32", a), ("static (random)", b)):
        print(f"{name:16s} {r['test_acc']:8.4f} {r['size_bytes'] / 1024:9.1f} {r['b1']:8.3f} {r['b128']:9.2f}")
    print(f"size ratio {a['size_bytes'] / b['size_bytes']:.2f}x, speed-up b1 {a['b1'] / b['b1']:.2f}x, "
          f"b128 {a['b128'] / b['b128']:.2f}x")
    print("saved static_quant.json")
