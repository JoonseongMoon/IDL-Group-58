"""What produced a run, and what a frozen confirmatory run must contain (doc 16 A12).

code_hash        sha256 over every Python file of the pipeline (cleanstudy/ and the top level scripts), with line
                 endings normalised so a Windows and a Linux checkout of the same commit agree
git_info         commit, and whether the working tree differs from it (uncommitted or untracked files)
config_hash      sha256 of the configuration, leaving out keys that change where a run executes but not its
                 numbers (CPU workers, device, open_outer)
expected_ensembles   the sealed keys family|arm|rule|run that one outer split of a configuration must write
provenance       everything above in one dict, written into manifest.json and outer_test_sealed.json
frozen_code_diff the pipeline files that differ from the frozen code, for the runner and the scorer
check_resume     stops a runner that would add splits to a folder holding splits from another configuration
                 or other code

A git commit alone does not pin the code, since files can change after the commit. The code hash does, and
freeze.py keeps both, plus the data hashes, the development pool and the margins, in freeze.json."""
import hashlib
import json
import os
import subprocess

from . import config as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXECUTION_ONLY = {"cpu_workers", "device", "open_outer"}


def code_files(root=ROOT):
    files = [f for f in os.listdir(root) if f.endswith(".py")]
    files += [os.path.join("cleanstudy", f) for f in os.listdir(os.path.join(root, "cleanstudy")) if f.endswith(".py")]
    return sorted(f.replace(os.sep, "/") for f in files)


def file_hash(path):
    return hashlib.sha256(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()


def code_hash(root=ROOT):
    per = {f: file_hash(os.path.join(root, f)) for f in code_files(root)}
    total = hashlib.sha256("\n".join(f"{f} {h}" for f, h in per.items()).encode()).hexdigest()
    return total, per


def frozen_code_diff(fz):
    """Files whose current hash differs from freeze.json, or that were added or removed. Empty when the code is
    the frozen code."""
    total, per = code_hash()
    if total == fz["code"]["sha256"]:
        return []
    frozen = fz["code"]["files"]
    return sorted(f for f in set(per) | set(frozen) if per.get(f) != frozen.get(f)) or ["(code hash differs)"]


def git_info(root=ROOT):
    def run(*args):
        try:
            r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=30)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")  # None when git could not report the state, which is not clean
    return {"commit": commit or "unknown", "dirty": None if status is None else bool(status),
            "changed_files": status.splitlines()[:50] if status else []}


def result_config(cfg):
    return {k: v for k, v in cfg.items() if k not in EXECUTION_ONLY}


def config_hash(cfg):
    return hashlib.sha256(json.dumps(result_config(cfg), sort_keys=True, default=str).encode()).hexdigest()


def expected_ensembles(cfg):
    keys = [f"mlp|{a}|{r}|{j}" for a, r, j in C.mlp_runs(cfg)]
    for fam in cfg["tabular_models"]:
        keys += [f"{fam}|{a}|{r}|{j}" for a, r, j in C.tabular_runs(cfg, fam)]
    return sorted(keys)


def provenance(cfg):
    total, _ = code_hash()
    return {"code_sha256": total, "git": git_info(), "config_sha256": config_hash(cfg)}


def check_resume(out_root, cfg, finished_marker="timing.json"):
    """Every finished split folder under out_root must come from this configuration and this code."""
    if not os.path.isdir(out_root):
        return
    want_cfg, want_code = config_hash(cfg), code_hash()[0]
    bad = []
    for g in sorted(os.listdir(out_root)):
        folder = os.path.join(out_root, g)
        if not os.path.exists(os.path.join(folder, finished_marker)):
            continue
        seal_path = os.path.join(folder, "outer_test_sealed.json")
        seal = json.load(open(seal_path)) if os.path.exists(seal_path) else {}
        if seal.get("config_sha256") != want_cfg or seal.get("code_sha256") != want_code:
            bad.append(g)
    if bad:
        raise SystemExit(f"{out_root} holds finished splits from another configuration or other code: {bad}. "
                         f"Use a new output folder rather than mixing runs.")
