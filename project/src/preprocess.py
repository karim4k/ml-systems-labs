"""Step 3: leakage-safe preparation. Drop `duration` (known only after the call), add the derived flag,
split stratified into train / val / test FIRST, drop duplicates from train only, and build the
preprocessing transformer that is fitted on the training rows only (inside the model pipeline)."""
import hashlib
import json
import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import load_config, set_seed, RESULTS, PROCESSED
from ingest import read_raw


def onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:            # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_transformer(cfg):
    num = cfg["features"]["numeric"] + cfg["features"]["derived"]
    cat = cfg["features"]["categorical"]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", onehot(), cat),          # 'unknown' is kept as its own category
    ])


def prepare(cfg):
    set_seed(cfg["seed"])
    df = read_raw(cfg).drop(columns=cfg["data"]["leakage_drop"])
    df["contacted_before"] = (df["pdays"] != -1).astype(int)
    y = (df.pop(cfg["data"]["target"]) == cfg["data"]["positive"]).astype(int)
    s = cfg["split"]
    X_tmp, X_test, y_tmp, y_test = train_test_split(df, y, test_size=s["test"], stratify=y, random_state=cfg["seed"])
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=s["val"] / (1 - s["test"]),
                                                      stratify=y_tmp, random_state=cfg["seed"])
    dup = X_train.assign(_y=y_train).duplicated()
    X_train, y_train = X_train[~dup], y_train[~dup]
    return dict(train=(X_train, y_train), val=(X_val, y_val), test=(X_test, y_test), dropped_train_dups=int(dup.sum()))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


if __name__ == "__main__":
    cfg = load_config()
    os.makedirs(PROCESSED, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    d = prepare(cfg)
    info = {"dropped_train_duplicates": d["dropped_train_dups"], "leakage_dropped": cfg["data"]["leakage_drop"]}
    for part in ("train", "val", "test"):
        X, y = d[part]
        path = os.path.join(PROCESSED, f"{part}.csv")
        X.assign(y=y).to_csv(path, index=False)
        info[part] = dict(rows=len(X), positive_rate=round(float(y.mean()), 4), sha256=sha256(path))
        print(f"{part:5s} rows {len(X):6,}  positive rate {y.mean():.4f}  sha256 {info[part]['sha256'][:16]}...")
    Xt = make_transformer(cfg).fit(d["train"][0]).transform(d["train"][0])
    info["n_features_after_encoding"] = int(Xt.shape[1])
    with open(os.path.join(RESULTS, "split_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"dropped {d['dropped_train_dups']} duplicate rows from train only; "
          f"{Xt.shape[1]} features after encoding (fitted on train only)")
    print("saved split CSVs in data\\bank\\processed (not committed) and split_info.json (hashes)")
