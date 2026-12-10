"""Checks a confirmatory run folder against freeze.json before any outer test is scored (doc 16 A12).

Nothing here reads a label. The checks use the sealed files, their hashes and the run logs only, so they can run
at any time, including while the run is still going (score_sealed.py --check-only).

Every confirmatory source in freeze.json must have exactly one finished split folder, and every split folder
must be a confirmatory source. For each split
  outer_test_sealed.json   the configuration, code and data hashes equal the frozen ones, the folder name equals
                           the outer test, and the vote count equals the source's
  outer_test_sealed.npz    its sha256 equals the one recorded when it was written, it holds exactly the expected
                           ensembles, and each is a finite (votes, 3) array of probabilities summing to one
  balancing_choice.csv     one B1 or B2 choice per seed for the four group comparator and one B1t or B2t choice per
                           seed for the three group comparator, for every seed and nothing else, when the arms ran
  fallback                 every rule component in fallback_log.csv is logged for RULE, C1 and C2, every model of that
                           rule, fold and arm is marked as replaced by an A0 component in inner_validation.csv, nothing
                           else is marked as replaced, and class_support.csv flags the same components as failed
Returns a list of problems. An empty list means the folder may be scored."""
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

FALLBACK_ARMS = {"RULE", "C1", "C2"}


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_fallback(folder):
    probs = []
    fb_path, iv_path = os.path.join(folder, "fallback_log.csv"), os.path.join(folder, "inner_validation.csv")
    if not os.path.exists(fb_path) or not os.path.exists(iv_path):
        return ["fallback_log.csv or inner_validation.csv missing"]
    fb = pd.read_csv(fb_path)
    iv = pd.read_csv(iv_path)
    iv["replaced_by"] = iv.get("replaced_by", pd.Series("", index=iv.index)).fillna("").astype(str)
    failed = set(zip(fb.inner_fold, fb.rule))
    for (k, r), g in fb.groupby(["inner_fold", "rule"]):
        if sorted(g.arm) != sorted(FALLBACK_ARMS):
            probs.append(f"fallback for {r} in inner fold {k} is logged for {sorted(g.arm)}, not RULE, C1 and C2")
    in_failed = np.array([(k, r) in failed for k, r in zip(iv.inner_fold, iv.rule)], dtype=bool)
    target = in_failed & iv.arm.isin(FALLBACK_ARMS).values
    replaced = (iv.replaced_by != "").values
    if (target & ~replaced).any():
        bad = iv[target & ~replaced][["family", "arm", "rule", "inner_fold"]].drop_duplicates()
        probs.append(f"{int((target & ~replaced).sum())} models of failed components were trained instead of replaced: "
                     f"{bad.head(5).to_dict('records')}")
    if (replaced & ~target).any():
        bad = iv[replaced & ~target][["family", "arm", "rule", "inner_fold"]].drop_duplicates()
        probs.append(f"{int((replaced & ~target).sum())} models are marked as replaced with no logged failure: "
                     f"{bad.head(5).to_dict('records')}")
    if replaced.any() and not iv.replaced_by[replaced].str.contains("A0").all():
        probs.append("a replacement does not name an A0 component")
    sup_path = os.path.join(folder, "class_support.csv")
    if os.path.exists(sup_path):
        sup = pd.read_csv(sup_path)
        rs = sup[sup.arm == "RULE"]
        flagged = set(zip(rs[rs.failed.astype(bool)].inner_fold, rs[rs.failed.astype(bool)].rule))
        if flagged != failed:
            probs.append(f"class_support.csv flags {sorted(flagged)} as failed, fallback_log.csv {sorted(failed)}")
    else:
        probs.append("class_support.csv missing")
    return probs


BALANCING = {"four_group": ("B1", "B2"), "three_group": ("B1t", "B2t")}


def check_balancing(folder, cfg):
    """The choice H2 and H2m read for every seed. The scorer averages over the seeds it finds, so a missing row
    would silently change which runs enter a source's balancing score."""
    need = {c: arms for c, arms in BALANCING.items() if set(arms) <= set(cfg["mlp_arms"])}
    if not need:
        return []
    path = os.path.join(folder, "balancing_choice.csv")
    if not os.path.exists(path):
        return ["balancing_choice.csv missing"]
    b = pd.read_csv(path)
    if not {"comparator", "run", "balancing_choice"} <= set(b.columns):
        return ["balancing_choice.csv lacks the comparator, run or balancing_choice column"]
    probs = []
    seeds = set(range(cfg["main_seeds"]))
    for comp, arms in need.items():
        c = b[b.comparator == comp]
        runs = c.run.astype(int).tolist()
        if sorted(runs) != sorted(seeds):
            probs.append(f"balancing_choice.csv has runs {sorted(runs)} for {comp}, expected one each of {sorted(seeds)}")
        if not c.balancing_choice.isin(arms).all():
            probs.append(f"balancing_choice.csv chooses {sorted(set(c.balancing_choice) - set(arms))} for {comp}, "
                         f"expected {arms[0]} or {arms[1]}")
    extra = set(b.comparator) - set(need)
    if extra:
        probs.append(f"balancing_choice.csv has unexpected comparators {sorted(extra)}")
    return probs


def check_split(folder, fz, n_votes):
    """Problems for one split folder. n_votes maps group id to the number of votes in the source."""
    g = os.path.basename(os.path.normpath(folder))
    p = []
    for f in ("timing.json", "outer_test_sealed.json", "outer_test_sealed.npz"):
        if not os.path.exists(os.path.join(folder, f)):
            return [f"{g}: not finished, {f} missing"]
    seal = json.load(open(os.path.join(folder, "outer_test_sealed.json")))
    if seal.get("outer_test") != g:
        p.append(f"folder {g} holds the outer test of {seal.get('outer_test')}")
    for key, want, what in (("config_sha256", fz["config_sha256"], "configuration"),
                            ("code_sha256", fz["code"]["sha256"], "code"),
                            ("data_sha256", fz["data"]["sha256"], "data")):
        if seal.get(key) != want:
            p.append(f"{g}: {what} differs from the frozen {what}")
    if seal.get("n_test_votes") != n_votes.get(seal.get("outer_test")):
        p.append(f"{g}: {seal.get('n_test_votes')} sealed votes, the source has {n_votes.get(seal.get('outer_test'))}")
    npz = os.path.join(folder, "outer_test_sealed.npz")
    if _sha(npz) != seal.get("sha256"):
        p.append(f"{g}: outer_test_sealed.npz does not match the sha256 recorded when it was sealed")
        return p
    z = np.load(npz)
    have, want = set(z.files), set(fz["expected_ensembles"])
    if have != want:
        p.append(f"{g}: {len(want - have)} expected ensembles missing {sorted(want - have)[:5]}, "
                 f"{len(have - want)} unexpected {sorted(have - want)[:5]}")
    n = seal.get("n_test_votes")
    for key in sorted(have & want):
        a = z[key]
        if a.shape != (n, 3) or not np.isfinite(a).all() or (a < -1e-6).any() or not np.allclose(a.sum(1), 1, atol=1e-3):
            p.append(f"{g}: {key} is not a ({n}, 3) array of probabilities")
    p += [f"{g}: {m}" for m in check_balancing(folder, fz["config"])]
    p += [f"{g}: {m}" for m in check_fallback(folder)]
    return p


def check_run(runs, fz, n_votes):
    """Problems for the whole run folder, and the folders that would be scored."""
    folders = {os.path.basename(f): f for f in sorted(glob.glob(os.path.join(runs, "G*"))) if os.path.isdir(f)}
    conf = list(fz["confirmatory_sources"])
    probs = []
    missing = [g for g in conf if g not in folders]
    if missing:
        probs.append(f"{len(missing)} of {len(conf)} confirmatory splits have no folder: {missing}")
    extra = sorted(set(folders) - set(conf))
    if extra:
        probs.append(f"folders that are not confirmatory splits in the freeze file: {extra}")
    for g in conf:
        if g in folders:
            probs += check_split(folders[g], fz, n_votes)
    seen = {}
    for g, f in folders.items():
        sp = os.path.join(f, "outer_test_sealed.json")
        if os.path.exists(sp):
            seen.setdefault(json.load(open(sp)).get("outer_test"), []).append(g)
    probs += [f"outer test {t} sealed in more than one folder {v}" for t, v in seen.items() if len(v) > 1]
    return probs, [folders[g] for g in conf if g in folders]
