"""Step 1: download UCI Bank Marketing (if needed), read bank-full.csv, log rows and columns.
The UCI zip contains bank.zip, which contains bank-full.csv (separator ';').
If the download fails, download the zip by hand from the UCI page and put bank-full.csv in data\\bank\\."""
import io
import json
import os
import urllib.request
import zipfile

import pandas as pd

from common import load_config, raw_path, RESULTS


def download(cfg):
    path = raw_path(cfg)
    if os.path.exists(path):
        print(f"found {path}, no download needed")
        return path
    os.makedirs(cfg["data"]["raw_dir"], exist_ok=True)
    print(f"downloading {cfg['data']['url']} ...")
    outer = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(cfg["data"]["url"], timeout=60).read()))
    names = outer.namelist()
    if cfg["data"]["raw_file"] in names:
        data = outer.read(cfg["data"]["raw_file"])
    else:
        inner_name = next(n for n in names if n.endswith("bank.zip"))
        data = zipfile.ZipFile(io.BytesIO(outer.read(inner_name))).read(cfg["data"]["raw_file"])
    with open(path, "wb") as f:
        f.write(data)
    print(f"saved {path} ({len(data):,} bytes)")
    return path


def read_raw(cfg):
    return pd.read_csv(raw_path(cfg), sep=";")


if __name__ == "__main__":
    cfg = load_config()
    os.makedirs(RESULTS, exist_ok=True)
    download(cfg)
    df = read_raw(cfg)
    y = df[cfg["data"]["target"]]
    info = dict(rows=len(df), columns=list(df.columns), n_columns=df.shape[1],
                target_counts=y.value_counts().to_dict(),
                positive_rate=round(float((y == cfg["data"]["positive"]).mean()), 4))
    with open(os.path.join(RESULTS, "ingest.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"rows {info['rows']:,}  columns {info['n_columns']}: {info['columns']}")
    print(f"target counts {info['target_counts']}  positive rate {info['positive_rate']}")
