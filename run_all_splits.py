"""The confirmatory run over the outer splits listed in freeze.json (doc 16 gates 1 to 5, A12).

The configuration, including the A8 rung, comes from freeze.json (written by freeze.py), never from the command
line. The run stops before training anything if the code differs from the frozen code, or if the output folder
already holds a finished split from another configuration or other code. Each split writes its own folder. A
finished split (timing.json present) is skipped, so the run can resume with the same command. Outer test sources
stay sealed. score_sealed.py opens them once, at the end.

Development pool sources are not in freeze.json's confirmatory list, because run_dev_pool.py already ran them.
They stay in training, weighting and validation for every confirmatory split.

Only settings that do not change any number may be given here: CPU workers and the device.
Usage: python run_all_splits.py --data data --freeze freeze.json --out runs/final --cpu-workers 12"""
import argparse
import json
import os

from cleanstudy import config as C
from cleanstudy.data import load_primary, source_table
from cleanstudy.provenance import check_resume, config_hash, frozen_code_diff
from cleanstudy.run_split import run_outer_split


def load_frozen(path, cpu_workers=None, device=None):
    fz = json.load(open(path))
    if not fz.get("frozen"):
        raise SystemExit(f"{path} is not a freeze file written by freeze.py")
    changed = frozen_code_diff(fz)
    if changed:
        raise SystemExit(f"The code differs from the frozen code in {changed}. Check out the frozen commit "
                         f"{fz['code']['git_commit']} and run again.")
    cfg = dict(fz["config"])
    cfg.update({"cpu_workers": cpu_workers or C.PROTOCOL["cpu_workers"], "device": device or "auto", "open_outer": False})
    if config_hash(cfg) != fz["config_sha256"]:
        raise SystemExit("The configuration read back from the freeze file does not match its own hash")
    return fz, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--freeze", required=True, help="freeze.json written by freeze.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu-workers", type=int)
    ap.add_argument("--device")
    ap.add_argument("--only", nargs="*", help="run only these confirmatory group ids (for splitting the run over days)")
    a = ap.parse_args()
    fz, cfg = load_frozen(a.freeze, a.cpu_workers, a.device)
    d, info = load_primary(a.data)
    if info["sha256"] != fz["data"]["sha256"]:
        raise SystemExit("Data files differ from the frozen data")
    st = source_table(d)
    conf = fz["confirmatory_sources"]
    if a.only and set(a.only) - set(conf):
        raise SystemExit(f"--only names sources outside the confirmatory list: {sorted(set(a.only) - set(conf))}")
    check_resume(a.out, cfg)
    os.makedirs(a.out, exist_ok=True)
    print(f"{len(conf)} confirmatory splits, config {fz['config_sha256'][:12]}, code {fz['code']['sha256'][:12]}")
    for _, row in st.iterrows():
        if row.group_id not in conf or (a.only and row.group_id not in a.only):
            continue
        out = os.path.join(a.out, row.group_id)
        if os.path.exists(os.path.join(out, "timing.json")):
            print(f"{row.group_id} done, skipping")
            continue
        run_outer_split(d, info, int(row.src), cfg, out)


if __name__ == "__main__":
    main()
