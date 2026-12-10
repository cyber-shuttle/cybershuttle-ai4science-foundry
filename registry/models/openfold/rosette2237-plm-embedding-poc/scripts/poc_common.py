"""Shared, dependency-free helpers for the PoC scripts: paths, TSV/JSON I/O, checksums, the arm registry
(config/arms.tsv) and the test-set groups. Nothing here reads environment variables at import time, so the
unit tests in tests/ can import it without a configured cluster environment."""
import csv
import hashlib
import json
import os
from pathlib import Path

POC_DIR = Path(__file__).resolve().parents[1]
COMMITTED_RESULTS = POC_DIR / "results"  # the git copy; POC_RESULTS may point elsewhere for verification runs
LOGS = COMMITTED_RESULTS / "logs"        # Slurm logs of the runs behind the committed results
ARMS_TSV = POC_DIR / "config" / "arms.tsv"
GROUPS = ("msa109", "post72")            # chains with / without OpenProteinSet MSAs; all181 = both
N_EXPECTED = {"msa109": 109, "post72": 72, "all181": 181}


def env_path(name):
    """A directory from config.sh, with a clear message when the environment was not set up."""
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set: run 'source scripts/config.sh && activate_env' from the PoC "
                         "directory first (see README.md)")
    return Path(value)


def results_dir():
    """Where scripts write their small outputs (POC_RESULTS; default: the committed results/ directory)."""
    return Path(os.environ.get("POC_RESULTS") or COMMITTED_RESULTS)


def read_tsv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_arms(path=ARMS_TSV):
    """Arm registry: {arm: {task, arm, model, targets, inputs, role}}, in file order.

    task is an int for arms run by run_arm.sh and None for the recipe's reference runs (model 'reference').
    """
    arms = {}
    for row in read_tsv(path):
        name = row["arm"]
        if name in arms:
            raise ValueError(f"{path}: duplicate arm {name}")
        if row["model"] not in ("msa", "soloseq", "reference"):
            raise ValueError(f"{path}: arm {name}: unknown model {row['model']!r}")
        if row["targets"] not in ("msa109", "all181"):
            raise ValueError(f"{path}: arm {name}: unknown target set {row['targets']!r}")
        arms[name] = {**row, "task": None if row["task"] == "-" else int(row["task"])}
    return arms


def arm_groups(arm):
    """Target groups an arm is summarized over: MSA and template arms cover msa109 only."""
    return ["msa109"] if arm["targets"] == "msa109" else ["msa109", "post72", "all181"]


def load_manifest(results=None):
    """Rows of poc_manifest.tsv (tag, group, cameo_date, length, ...)."""
    return read_tsv(Path(results or results_dir()) / "poc_manifest.tsv")


def test_groups(manifest):
    """{'msa109': [tags], 'post72': [tags], 'all181': [tags]}, each sorted."""
    groups = {g: sorted(r["tag"] for r in manifest if r["group"] == g) for g in GROUPS}
    groups["all181"] = sorted(groups["msa109"] + groups["post72"])
    return groups
