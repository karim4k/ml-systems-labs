"""Project milestone: deployed prototype of the lead-scoring model.
    python -m uvicorn serve:app --app-dir project/src --port 8001     (docs: http://127.0.0.1:8001/docs)"""
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ml-systems-labs/project
MODEL_NAME = os.environ.get("PROJECT_MODEL", "gradient_boosting")
MODEL_PATH = os.path.join(PROJECT, "models", f"{MODEL_NAME}.joblib")
METRICS = os.path.join(PROJECT, "results", "metrics.json")
LOG_PATH = os.environ.get("PROJECT_LOG", os.path.join(PROJECT, "logs", "requests.jsonl"))
YN = Literal["yes", "no"]


class Lead(BaseModel):
    """One client, raw fields as in bank-full.csv (without `duration` and the target `y`)."""
    model_config = ConfigDict(extra="forbid")       # unknown fields (e.g. 'duration') -> 400
    age: int = Field(ge=18, le=100)
    job: Literal["admin.", "unknown", "unemployed", "management", "housemaid", "entrepreneur", "student",
                 "blue-collar", "self-employed", "retired", "technician", "services"]
    marital: Literal["married", "divorced", "single"]
    education: Literal["unknown", "secondary", "primary", "tertiary"]
    default: YN
    balance: int = Field(ge=-100_000, le=1_000_000)
    housing: YN
    loan: YN
    contact: Literal["unknown", "telephone", "cellular"]
    day: int = Field(ge=1, le=31)
    month: Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    campaign: int = Field(ge=1, le=100)
    pdays: int = Field(ge=-1, le=1000)              # -1 = never contacted before
    previous: int = Field(ge=0, le=300)
    poutcome: Literal["unknown", "other", "failure", "success"]


class Leads(BaseModel):
    leads: List[Lead] = Field(min_length=1, max_length=1000)


_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"{MODEL_PATH} not found: run  python project\\src\\run_all.py  first")
    app.state.model = joblib.load(MODEL_PATH)       # loaded ONCE
    with open(METRICS) as f:
        m = json.load(f)["models"][MODEL_NAME]
    app.state.threshold = float(m["threshold"])
    app.state.info = dict(model=MODEL_NAME, size_kb=round(os.path.getsize(MODEL_PATH) / 1024, 1),
                          threshold=app.state.threshold, test_pr_auc=m["test_pr_auc"], lift_top20=m["lift_top20"])
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    app.state.log = open(LOG_PATH, "a", encoding="utf-8")
    yield
    app.state.log.close()


app = FastAPI(title="Lead scoring (UCI Bank Marketing) - prototype", version="0.1", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def bad_body(request: Request, exc: RequestValidationError):
    detail = [f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:10]]
    return JSONResponse(status_code=400, content={"error": "invalid lead", "detail": detail})


def score(leads):
    t0 = time.perf_counter()
    df = pd.DataFrame([l.model_dump() for l in leads])
    df["contacted_before"] = (df["pdays"] != -1).astype(int)
    p = app.state.model.predict_proba(df)[:, 1]
    ms = (time.perf_counter() - t0) * 1000
    out = [dict(score=round(float(s), 5), call=bool(s >= app.state.threshold)) for s in p]
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    with _lock:
        for o in out:
            app.state.log.write(json.dumps(dict(time=now, **o, latency_ms=round(ms / len(out), 4))) + "\n")
        app.state.log.flush()
    return out, ms


@app.get("/health")
def health():
    return {"status": "ok", **app.state.info}


@app.post("/predict")
def predict(lead: Lead):
    """Score one lead. `call` = score >= threshold (max F1 on validation)."""
    (o,), ms = score([lead])
    return {**o, "threshold": app.state.threshold, "latency_ms": round(ms, 3)}


@app.post("/predict_batch")
def predict_batch(body: Leads):
    """Score up to 1000 leads, ranked best first (call the top 20% first)."""
    out, ms = score(body.leads)
    ranked = sorted(range(len(out)), key=lambda i: -out[i]["score"])
    return {"results": out, "ranking": ranked, "threshold": app.state.threshold, "latency_ms": round(ms, 3)}