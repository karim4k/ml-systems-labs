"""Step 4: train the baselines (logistic regression and gradient-boosted trees) on the leakage-safe split,
choose the decision threshold on VALIDATION (max F1), report everything once on TEST,
save the models and metrics.json.

Class imbalance (~11% yes): balanced class weights, applied to the training rows only.
"""
import json
import os
import statistics
import sys
import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from common import load_config, set_seed, RESULTS, MODELS
from preprocess import prepare, make_transformer


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])


def lift_at(y, p, frac):
    """Share of all positives found in the top `frac` of scored leads, and lift vs random calling."""
    n = int(round(len(y) * frac))
    top = np.argsort(-p)[:n]
    captured = float(np.asarray(y)[top].sum() / np.asarray(y).sum())
    return captured, captured / frac


def latency_ms(model, row, repeats):
    for _ in range(10):
        model.predict_proba(row)
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba(row)
        t.append((time.perf_counter() - t0) * 1000)
    return statistics.median(t)


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(MODELS, exist_ok=True)
    d = prepare(cfg)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = d["train"], d["val"], d["test"]
    w = compute_sample_weight("balanced", ytr)

    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=cfg["seed"]),
        "gradient_boosting": HistGradientBoostingClassifier(random_state=cfg["seed"]),
    }
    out = {"dataset": "UCI Bank Marketing (bank-full.csv)", "seed": cfg["seed"],
           "split": {k: dict(rows=len(v[0]), positive_rate=round(float(v[1].mean()), 4))
                     for k, v in (("train", d["train"]), ("val", d["val"]), ("test", d["test"]))},
           "leakage_dropped": cfg["data"]["leakage_drop"], "class_weighting": "balanced (train only)",
           "threshold_rule": "max F1 on validation", "versions": {"python": sys.version.split()[0],
                                                                  "scikit-learn": sklearn.__version__},
           "random_calling_positive_rate": round(float(yte.mean()), 4), "models": {}}
    for name, clf in models.items():
        pipe = Pipeline([("prep", make_transformer(cfg)), ("clf", clf)])
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr, clf__sample_weight=w)
        train_s = time.perf_counter() - t0
        thr = best_threshold(yva, pipe.predict_proba(Xva)[:, 1])
        p = pipe.predict_proba(Xte)[:, 1]
        pred = (p >= thr).astype(int)
        captured, lift = lift_at(yte, p, cfg["eval"]["top_frac"])
        path = os.path.join(MODELS, f"{name}.joblib")
        joblib.dump(pipe, path)
        m = dict(test_pr_auc=round(average_precision_score(yte, p), 4), test_roc_auc=round(roc_auc_score(yte, p), 4),
                 test_f1=round(f1_score(yte, pred), 4), test_precision=round(precision_score(yte, pred), 4),
                 test_recall=round(recall_score(yte, pred), 4), test_accuracy=round(accuracy_score(yte, pred), 4),
                 threshold=round(thr, 4), val_pr_auc=round(average_precision_score(yva, pipe.predict_proba(Xva)[:, 1]), 4),
                 yes_captured_top20=round(captured, 4), lift_top20=round(lift, 2),
                 size_bytes=os.path.getsize(path), train_time_s=round(train_s, 2),
                 latency_b1_ms=round(latency_ms(pipe, Xte.iloc[[0]], cfg["eval"]["latency_repeats"]), 3))
        out["models"][name] = m
        print(f"\n{name}:")
        for k, v in m.items():
            print(f"  {k:20s} {v}")
    with open(os.path.join(RESULTS, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved project\\models\\*.joblib and project\\results\\metrics.json")
