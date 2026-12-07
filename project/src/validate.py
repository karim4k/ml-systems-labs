"""Step 2: validate the raw data (report only, nothing is changed): schema, types, ranges,
allowed categories, missing values ('unknown' is the dataset's missing marker), duplicates."""
import json
import os

from common import load_config, RESULTS
from ingest import read_raw

ALLOWED = {
    "job": ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired", "self-employed",
            "services", "student", "technician", "unemployed", "unknown"],
    "marital": ["divorced", "married", "single"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "default": ["no", "yes"], "housing": ["no", "yes"], "loan": ["no", "yes"],
    "contact": ["cellular", "telephone", "unknown"],
    "month": ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "poutcome": ["failure", "other", "success", "unknown"],
    "y": ["no", "yes"],
}
RANGES = {"age": (18, 100), "day": (1, 31), "campaign": (1, 100), "pdays": (-1, 1000), "previous": (0, 300)}

if __name__ == "__main__":
    cfg = load_config()
    df = read_raw(cfg)
    expected = cfg["features"]["numeric"] + cfg["features"]["categorical"] + cfg["data"]["leakage_drop"] + [cfg["data"]["target"]]
    rep = {"rows": len(df),
           "missing_columns": sorted(set(expected) - set(df.columns)),
           "unexpected_columns": sorted(set(df.columns) - set(expected)),
           "dtypes": {c: str(t) for c, t in df.dtypes.items()},
           "nan_counts": {c: int(v) for c, v in df.isna().sum().items() if v},
           "unknown_counts": {c: int((df[c] == "unknown").sum()) for c in df.columns
                              if df[c].dtype == object and (df[c] == "unknown").any()},
           "range_violations": {c: int(((df[c] < lo) | (df[c] > hi)).sum()) for c, (lo, hi) in RANGES.items()},
           "category_violations": {c: sorted(set(df[c].unique()) - set(v)) for c, v in ALLOWED.items()},
           "duplicate_rows": int(df.duplicated().sum()),
           "pdays_minus1_share": round(float((df["pdays"] == -1).mean()), 4),
           "numeric_summary": df.describe().round(2).to_dict()}
    with open(os.path.join(RESULTS, "validation_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    for k in ("rows", "missing_columns", "unexpected_columns", "nan_counts", "unknown_counts",
              "range_violations", "category_violations", "duplicate_rows", "pdays_minus1_share"):
        print(f"{k:22s} {rep[k]}")
    print("saved validation_report.json")
