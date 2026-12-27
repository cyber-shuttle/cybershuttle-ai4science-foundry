# Custos-gated DimeNet++ inference (research)

**Status:** working proof of concept, local CPU only. Assignments 5 and 6, Georgia Tech VIP, Custos track.
**Author:** Temitope Aderibigbe. **Collaborator:** Adesh Srivastava (DimeNet++ recipe, PR #47).

## Research question

Can Apache Airavata Custos control who is allowed to run a Foundry model's inference, and what does it
take to connect a scientific model to Custos authentication?

This folder puts Custos's Keycloak sign-in and a role check in front of **DimeNet++**
(PyTorch Geometric `DimeNetPlusPlus`, pretrained on QM9, target 7 = U0 in eV). Every request must carry a
Keycloak access token from the Custos realm. The gateway verifies it, checks the user's role, runs
DimeNet++ on one QM9 test molecule, and writes every decision to an audit log.

```
user --(Keycloak token)--> gateway :8090 --checks--> signature, issuer, expiry, client, role
                                         --if allowed--> DimeNet++ on one QM9 molecule --> prediction
                                         --always-->     /data/audit.log
```

## Files

| Path | What it is |
| --- | --- |
| `gateway.py` | **Primary implementation.** FastAPI service: token verification (RS256 via Keycloak JWKS), role check, DimeNet++ inference, audit log, timing split |
| `run_experiments.py` | **Experiments.** Access-control cases, 10-molecule check, and an N-molecule benchmark (default 1000) |
| `Dockerfile` | Pinned CPU environment (see dependency notes) |
| `results/experiment_output.txt` | **Execution evidence:** full console output of `run_experiments.py` |
| `results/results_benchmark.csv` | Per-request results of the 1000-molecule benchmark |
| `results/audit.log` | Gateway audit log (every allow, deny, reject and error) |
| `results/host_token_test.txt` | A token requested from the Windows host, accepted by the gateway |
| `results/fig_latency.png`, `results/fig_error.png` | Figures below |

## Requirements

- Docker (tested with Docker Desktop on Windows, WSL2 backend)
- A local Custos stack: Postgres and Keycloak from
  [apache/airavata-custos](https://github.com/apache/airavata-custos) `dev-ops/compose`
  (`docker compose up -d db keycloak`, see its `INSTALL.md`). The gateway joins the `compose_default` network.
- Internet on first run: about 2.5 GB of Python packages at build time; QM9 and the pretrained checkpoint at first start.

## Data and model acquisition

Nothing to download by hand. On first start the gateway calls PyG's `QM9(root=...)`, which fetches the
pre-processed `qm9_v3.zip` from `data.pyg.org`, and `DimeNetPlusPlus.from_qm9_pretrained(...)`, which
downloads the original TensorFlow checkpoint from the `gasteigerjo/dimenet` GitHub repo and converts it.
Both are cached in the `dimenet-data` Docker volume. The QM9 test split used is PyG's (10,831 molecules).

## Run it

1. **Configure Keycloak** (once) — a client for the gateway, a role, and the role for dev user `pi`:
   ```
   docker exec custos_keycloak /opt/keycloak/bin/kcadm.sh config credentials --server http://localhost:8080 --realm master --user admin --password admin
   docker exec custos_keycloak /opt/keycloak/bin/kcadm.sh create clients -r custos -s clientId=dimenet-gateway -s publicClient=true -s directAccessGrantsEnabled=true -s standardFlowEnabled=false -s enabled=true
   docker exec custos_keycloak /opt/keycloak/bin/kcadm.sh create roles -r custos -s name=dimenet-user
   docker exec custos_keycloak /opt/keycloak/bin/kcadm.sh add-roles -r custos --uusername pi --rolename dimenet-user
   ```
2. **Build and start** (from this folder):
   ```
   docker build -t custos-dimenet-gateway .
   docker run -d --name dimenet-gateway --network compose_default -p 127.0.0.1:8090:8090 -v dimenet-data:/data custos-dimenet-gateway
   docker logs -f dimenet-gateway        # wait for "model loaded in ..."
   ```
3. **Run the experiments:**
   ```
   docker exec dimenet-gateway python run_experiments.py
   docker cp dimenet-gateway:/data/results_benchmark.csv results/
   docker cp dimenet-gateway:/data/audit.log results/
   ```
4. **Call it from the host** (optional):
   ```powershell
   $t = (Invoke-RestMethod -Method Post -Uri http://localhost:8081/realms/custos/protocol/openid-connect/token -Body @{grant_type="password"; client_id="dimenet-gateway"; username="pi@custos.local"; password="pi"}).access_token
   Invoke-RestMethod -Method Post -Uri http://localhost:8090/predict -Headers @{Authorization="Bearer $t"} -ContentType "application/json" -Body '{"index": 0}'
   ```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `CUSTOS_ISSUERS` | `http://localhost:8081/realms/custos,http://keycloak:8080/realms/custos` | Trusted `iss` values (comma-separated) |
| `CUSTOS_JWKS_URL` | `http://keycloak:8080/realms/custos/protocol/openid-connect/certs` | Keycloak signing keys |
| `GATEWAY_CLIENT_ID` | `dimenet-gateway` | Required `azp` claim |
| `REQUIRED_ROLE` | `dimenet-user` | Realm role needed to run inference |
| `DATA_DIR` | `/data` | QM9, checkpoint, audit log, benchmark CSV |
| `N_BENCH` | `1000` | Molecules in experiment 3 |

Two issuers are trusted because Keycloak writes the address it was reached at into `iss`: callers on the
host get `localhost:8081`, callers inside Docker get `keycloak:8080`. Both come from the same realm and keys.

## Dependency notes

PyG does not install these, and each was found by a failed run. TensorFlow is also required, because
`from_qm9_pretrained` converts the original TensorFlow checkpoint.

| Symptom | Cause | Fix |
| --- | --- | --- |
| `AttributeError: module 'numpy' has no attribute 'math'` | PyG 2.6.1 `dimenet_utils.py` uses `np.math`, removed in NumPy 2 | `numpy==1.26.4` |
| `ImportError: 'SparseTensor' requires 'torch-sparse'` | DimeNet++ builds bond-angle triplets with `SparseTensor` | `torch-sparse==0.6.18` |
| `ModuleNotFoundError: No module named 'torch_scatter'` | `torch_sparse` imports `torch_scatter` | `torch-scatter==2.1.2` |

## Results (local CPU run, Docker Desktop on Windows)

**Access control.** No token: 401. Valid token without the role (`researcher`): 403. Valid token with the
role (`pi`): 200. Tampered signature: 401. Out-of-range molecule: 400, audited. A token requested from the
host (`localhost:8081` issuer) is accepted (`results/host_token_test.txt`).

**1000 authorized requests** (QM9 test molecules 0-999), 1000/1000 succeeded in 45.1 s:

| Metric | Value |
| --- | --- |
| MAE vs. QM9 U0 | 5.63 meV (median 3.60, max 119.90) |
| Token + role check | median 0.22 ms, p95 0.26 ms |
| DimeNet++ inference | median 48.11 ms, p95 57.56 ms |
| Client round trip | median 50.59 ms, p95 60.22 ms |
| Auth share of server time | 0.52% |

![Time per request](results/fig_latency.png)

![Error distribution](results/fig_error.png)

Inference time steps from about 30 ms to about 50 ms between 17 and 18 atoms, and does not drift over the
run. The cause was not investigated. One hypothesis is that the number of bond-angle triplets crosses a size
where PyTorch's CPU kernels change behavior.

## Known limitations

- Authorization uses a Keycloak realm role, not a Custos project or allocation.
- The `dimenet-gateway` client allows password logins: local testing only.
- One molecule per request, CPU only, run locally; not yet run on CyberShuttle or PACE ICE.
- The admin/admin Keycloak credentials and the dev users are the Custos dev defaults.

## Continuing this work

1. Replace the role check in `verify()` with a Custos API call: is the user on a project with an active
   allocation for this model?
2. Record usage per request against that allocation, so the audit log becomes accounting.
3. Add a batch endpoint (PyG `DataLoader`, as in the recipe's `benchmark_pretrained.py`) and run behind
   the gateway on a GPU node.
4. Restrict tokens with an audience claim for the gateway instead of relying on `azp`.
