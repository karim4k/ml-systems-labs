"""python -m pytest project\\tests -v   (skipped where the model is not trained, e.g. CI)"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import serve  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(serve.MODEL_PATH), reason="model not trained here")

LEAD = dict(age=35, job="management", marital="married", education="tertiary", default="no", balance=1500,
            housing="yes", loan="no", contact="cellular", day=15, month="may", campaign=2, pdays=-1,
            previous=0, poutcome="unknown")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    serve.LOG_PATH = str(tmp_path_factory.mktemp("logs") / "requests.jsonl")
    from fastapi.testclient import TestClient
    with TestClient(serve.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict(client):
    r = client.post("/predict", json=LEAD)
    assert r.status_code == 200
    b = r.json()
    assert 0 <= b["score"] <= 1 and b["call"] == (b["score"] >= b["threshold"])


@pytest.mark.parametrize("change", [{"age": 5}, {"job": "astronaut"}, {"month": "May"}, {"campaign": 0},
                                    {"duration": 300}])
def test_invalid_400(client, change):
    r = client.post("/predict", json={**LEAD, **change})
    assert r.status_code == 400


def test_missing_field_400(client):
    lead = dict(LEAD)
    del lead["poutcome"]
    assert client.post("/predict", json=lead).status_code == 400


def test_batch_ranking(client):
    good = {**LEAD, "poutcome": "success", "pdays": 90, "previous": 2, "month": "mar"}
    r = client.post("/predict_batch", json={"leads": [LEAD, good]})
    assert r.status_code == 200
    b = r.json()
    scores = [x["score"] for x in b["results"]]
    assert b["ranking"][0] == max(range(2), key=lambda i: scores[i])