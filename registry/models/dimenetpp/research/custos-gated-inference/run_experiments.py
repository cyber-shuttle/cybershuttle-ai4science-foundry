# Licensed to the Apache Software Foundation (ASF) under the Apache License, Version 2.0.
# See gateway.py for the full license header.
"""Run the access-control and inference experiments against the gateway.

Run inside the gateway container:  docker exec dimenet-gateway python run_experiments.py
Set N_BENCH to change the size of experiment 3 (default 1000 molecules).
Per-request results of experiment 3 are written to /data/results_benchmark.csv.
"""
import csv
import json
import os
import statistics
import time

import requests

KC = os.environ.get("KC_TOKEN_URL", "http://keycloak:8080/realms/custos/protocol/openid-connect/token")
GW = "http://localhost:8090/predict"
CLIENT = os.environ.get("GATEWAY_CLIENT_ID", "dimenet-gateway")
N_BENCH = int(os.environ.get("N_BENCH", "1000"))
OUT = os.path.join(os.environ.get("DATA_DIR", "/data"), "results_benchmark.csv")


def token(user):
    r = requests.post(KC, data={"grant_type": "password", "client_id": CLIENT,
                                "username": f"{user}@custos.local", "password": user}, timeout=10)
    r.raise_for_status()
    return r.json()["access_token"]


def post(headers, index=0):
    t0 = time.perf_counter()
    r = requests.post(GW, json={"index": index}, headers=headers, timeout=120)
    rtt = (time.perf_counter() - t0) * 1000
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text
    return r.status_code, body, rtt


def call(label, headers, index=0):
    code, body, _ = post(headers, index)
    print(f"{label:<34} HTTP {code}  {json.dumps(body)}")
    return code, body


def pct(values, p):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


print("== Experiment 1: access control ==")
pi, researcher = token("pi"), token("researcher")
bearer = lambda t: {"Authorization": f"Bearer {t}"}
call("1. no token", {})
call("2. researcher (no role)", bearer(researcher))
call("3. pi (has role)", bearer(pi))
call("4. pi token, tampered", bearer(pi[:-4] + "AAAA"))
call("5. pi, out-of-range molecule", bearer(pi), index=10**6)

print("\n== Experiment 2: authorized inference on QM9 test molecules 0-9 ==")
errors = []
for i in range(10):
    code, body = call(f"pi, molecule {i}", bearer(pi), index=i)
    if code == 200:
        errors.append(body["abs_error_eV"])
if errors:
    print(f"MAE over {len(errors)} molecules: {statistics.mean(errors) * 1000:.1f} meV")

print(f"\n== Experiment 3: {N_BENCH} authorized requests (QM9 test molecules 0-{N_BENCH - 1}) ==")
rows, failures, issued = [], 0, time.time()
t_start = time.perf_counter()
for i in range(N_BENCH):
    if time.time() - issued > 120:  # refresh well inside the token lifetime
        pi, issued = token("pi"), time.time()
    code, body, rtt = post(bearer(pi), index=i)
    if code != 200:
        failures += 1
        print(f"molecule {i}: HTTP {code} {body}")
        continue
    rows.append({"index": i, "num_atoms": body["num_atoms"], "predicted_eV": body["predicted_U0_eV"],
                 "actual_eV": body["actual_U0_eV"], "abs_error_meV": round(body["abs_error_eV"] * 1000, 2),
                 "auth_ms": body["auth_ms"], "inference_ms": body["inference_ms"],
                 "server_ms": body["latency_ms"], "round_trip_ms": round(rtt, 2)})
    if (i + 1) % 250 == 0:
        print(f"  {i + 1}/{N_BENCH} done")
wall = time.perf_counter() - t_start

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

err = [r["abs_error_meV"] for r in rows]
auth = [r["auth_ms"] for r in rows]
inf = [r["inference_ms"] for r in rows]
rtt = [r["round_trip_ms"] for r in rows]
print(f"\nSuccessful requests: {len(rows)}/{N_BENCH}  (failures: {failures})  wall time: {wall:.1f} s")
print(f"MAE: {statistics.mean(err):.2f} meV   median abs error: {statistics.median(err):.2f} meV   "
      f"max: {max(err):.2f} meV")
print(f"Auth check (token + role):  median {statistics.median(auth):.2f} ms   p95 {pct(auth, 95):.2f} ms")
print(f"DimeNet++ inference:        median {statistics.median(inf):.2f} ms   p95 {pct(inf, 95):.2f} ms")
print(f"Client round trip:          median {statistics.median(rtt):.2f} ms   p95 {pct(rtt, 95):.2f} ms")
print(f"Auth share of server time:  {100 * sum(auth) / (sum(auth) + sum(inf)):.2f}%")
print(f"Per-request results written to {OUT}")
