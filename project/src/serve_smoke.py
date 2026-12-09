"""python project\\src\\serve_smoke.py   (server running on port 8001)"""
import json
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8001"
LEAD = dict(age=35, job="management", marital="married", education="tertiary", default="no", balance=1500,
            housing="yes", loan="no", contact="cellular", day=15, month="may", campaign=2, pdays=-1,
            previous=0, poutcome="unknown")


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


print("health        ->", *call("/health"))
print("new client    ->", *call("/predict", LEAD))
print("past success  ->", *call("/predict", {**LEAD, "poutcome": "success", "pdays": 90, "previous": 2, "month": "mar"}))
print("with duration ->", *call("/predict", {**LEAD, "duration": 300}))
print("bad job       ->", *call("/predict", {**LEAD, "job": "astronaut"}))