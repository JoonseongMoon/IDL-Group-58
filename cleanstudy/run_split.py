"""One complete outer split of the nested design (doc 16 sections 5 to 7 and 14).

Outputs, all in out_dir:
  run_log.txt                 progress log
  manifest.json               config, data hashes, library versions, device
  split_roles.json            inner groups, their F, P, S and cooling composition, and roles per inner fold
  separation_checks.txt       every source and row separation check that passed
  retention_components.csv    every rule in every inner fold, on that fold's training rows, with kept class counts
  retention_by_source.csv     the same per source
  class_support.csv           preference class counts in the training rows of every trained component (doc 16 A10)
  fallback_log.csv            failed components and what replaced them
  inner_validation.csv        every trained model or component with its best validation Brier score
  selection.csv               chosen setting per arm run and model family, with its mean validation Brier score
  balancing_choice.csv        B1 or B2 per seed (four group comparator, H2) and B1t or B2t (three group
                              mechanism comparator), chosen on inner validation
  timing.csv, timing.json     measured runtime per stage
  w2_weights_by_group.csv     mean learned weight by preference class and strong sensation, W2 variants
  w2_weight_curve.csv         mean learned weight by loss bin, and W2's raw weight function on a loss grid
  outer_test_sealed.npz/.json outer test probabilities and their hash, not scored (doc 16 A9)
  cross_source_duplicates.csv records shared across sources (provenance evidence)
"""
import hashlib
import json
import os
import platform
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from . import config as C
from .batched_mlp import DataTensors, device_report, pick_device, predict, train_batch, weight_diagnostics
from .data import cross_source_duplicates, source_table
from .metrics import brier_rows, logloss_rows, source_avg
from .rules import AFTER_R0, apply_rule, c1_keep, c2_keep, class_counts, failed_classes
from .splits import fold_roles, group_balance, inner_groups, verify_spec_rows, verify_split
from .tabular import run_component

# Arms whose classifier trains on the training groups only (doc 16 A10). Every other arm trains on the
# training and weighting groups together.
TRAIN_ONLY_ARMS = {"W2", "B1t", "B2t"}


def _seed(*parts):
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, msg):
        line = f"[{time.time() - self.t0:8.1f}s] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def _support_row(k, arm, rule, rep, y, failed=False, course=True):
    c = class_counts(y)
    return {"inner_fold": k + 1, "arm": arm, "rule": rule, "rep": rep, "course_rule": course, "n_train": int(len(y)),
            "n_cooler": int(c[0]), "n_no_change": int(c[1]), "n_warmer": int(c[2]), "min_class": int(c.min()),
            "failed": bool(failed)}


def build_fold(d, roles, k, cfg, outer, log):
    """Training sets for every arm in inner fold k.
    Returns components, validation rows, retention rows, retention by source, fallback rows and class support."""
    src = d.src.values
    yall = d.y.values
    tr_rows = np.where(np.isin(src, roles["train"]))[0]
    we_rows = np.where(np.isin(src, roles["weight"]))[0]
    va_rows = np.where(np.isin(src, roles["val"]))[0]
    pool = np.sort(np.concatenate([tr_rows, we_rows]))
    dp = d.iloc[pool].reset_index(drop=True)
    comps, ret, by_src, fb, sup = {}, [], [], [], []
    comps[("A0", "-", 0)] = {"train_idx": pool, "weights": None}
    sup.append(_support_row(k, "A0", "-", 0, yall[pool]))

    rule_seed = _seed(cfg["seed"], outer, k, "rule")
    all_rules = list(cfg["course_rules"]) + [r for r in cfg["retention_only_rules"] if r not in cfg["course_rules"]]
    for r in all_rules:
        keep, cpool, info = apply_rule(r, dp, seed=rule_seed)
        fails = failed_classes(dp.y.values, dp.y.values[keep])
        n_rm = int((~keep).sum())
        rm_by_class = class_counts(dp.y.values[~keep])
        kept_by_class = class_counts(dp.y.values[keep])
        srcs_before = set(dp.src.unique())
        srcs_after = set(dp.src.values[keep])
        ret.append({"inner_fold": k + 1, "rule": r, "course_rule": r in cfg["course_rules"],
                    "pool_rows": len(dp), "removed": n_rm, "removed_pct": round(100 * n_rm / len(dp), 2),
                    "removed_cooler": int(rm_by_class[0]), "removed_no_change": int(rm_by_class[1]),
                    "removed_warmer": int(rm_by_class[2]),
                    "kept_cooler": int(kept_by_class[0]), "kept_no_change": int(kept_by_class[1]),
                    "kept_warmer": int(kept_by_class[2]), "min_kept_class": int(kept_by_class.min()),
                    "removed_strong_sensation_pct": round(100 * float((~keep & dp.strong.values).sum()) / max(1, dp.strong.sum()), 2),
                    "sources_in_pool": len(srcs_before), "sources_emptied": len(srcs_before - srcs_after),
                    "control_pool_rows": int(cpool.sum()), "failed_classes": ";".join(C.CLASSES[c] for c in fails),
                    "nonzero_assignment": info.get("nonzero_assignment", ""),
                    "fitted": json.dumps(info)})
        g = pd.DataFrame({"src": dp.src.values, "rm": ~keep}).groupby("src").rm.agg(["size", "sum"])
        for s, row in g.iterrows():
            by_src.append({"inner_fold": k + 1, "rule": r, "src": int(s), "rows": int(row["size"]),
                           "removed": int(row["sum"])})
        if r not in cfg["course_rules"]:
            continue
        failed = len(fails) > 0
        if failed:
            for arm in ["RULE", "C1", "C2"]:
                fb.append({"inner_fold": k + 1, "rule": r, "arm": arm, "failed_classes": ";".join(C.CLASSES[c] for c in fails),
                           "replaced_by": "A0 component, same inner fold, setting and seed index"})
            log(f"  fold {k + 1}: {r} FAILED (removes every {', '.join(C.CLASSES[c] for c in fails)} vote), components fall back to A0")
        comps[("RULE", r, 0)] = {"train_idx": pool[keep], "weights": None, "failed": failed}
        sup.append(_support_row(k, "RULE", r, 0, dp.y.values[keep], failed))
        for j in range(cfg["control_reps"]):
            rng1 = np.random.default_rng(_seed(cfg["seed"], outer, k, r, "C1", j))
            rng2 = np.random.default_rng(_seed(cfg["seed"], outer, k, r, "C2", j))
            k1 = c1_keep(cpool, keep.sum(), rng1)
            k2 = c2_keep(cpool, keep, dp.src.values, dp.y.values, rng2)
            comps[("C1", r, j)] = {"train_idx": pool[k1], "weights": None, "failed": failed}
            comps[("C2", r, j)] = {"train_idx": pool[k2], "weights": None, "failed": failed}
            sup.append(_support_row(k, "C1", r, j, dp.y.values[k1], failed))
            sup.append(_support_row(k, "C2", r, j, dp.y.values[k2], failed))
    n_s = dp.groupby("src").y.transform("size").values.astype(float)
    comps[("B1", "-", 0)] = {"train_idx": pool, "weights": 1.0 / n_s}
    comps[("B2", "-", 0)] = {"train_idx": pool, "weights": 1.0 / np.sqrt(n_s)}
    # Three group balancing (mechanism comparator for W2, doc 16 A10). Same classifier rows as W2,
    # source sizes counted within those rows.
    n_t = pd.Series(src[tr_rows]).map(pd.Series(src[tr_rows]).value_counts()).values.astype(float)
    comps[("B1t", "-", 0)] = {"train_idx": tr_rows, "weights": 1.0 / n_t}
    comps[("B2t", "-", 0)] = {"train_idx": tr_rows, "weights": 1.0 / np.sqrt(n_t)}
    sup.append(_support_row(k, "B1t/B2t", "-", 0, yall[tr_rows]))
    # W2. Classifier on training groups, weighting network on the weighting group, meta rows drawn with
    # probability proportional to one over source size
    ms = src[we_rows]
    cnt = pd.Series(ms).map(pd.Series(ms).value_counts()).values.astype(float)
    prob = (1.0 / cnt) / (1.0 / cnt).sum()
    comps[("W2", "-", 0)] = {"train_idx": tr_rows, "weights": None, "meta_idx": we_rows, "meta_prob": prob}
    sup.append(_support_row(k, "W2", "-", 0, yall[tr_rows]))
    sup.append(_support_row(k, "W2_meta", "-", 0, yall[we_rows]))
    return comps, va_rows, ret, by_src, fb, sup


def run_outer_split(d, data_info, outer, cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    log = Logger(os.path.join(out_dir, "run_log.txt"))
    T = {}
    t_all = time.time()
    st = source_table(d)
    gid = dict(zip(st.src, st.group_id))
    scheme = cfg.get("inner_group_scheme", "v2")
    log(f"Outer test source {gid[outer]} ({int(st.loc[st.src == outer, 'rows'].iloc[0])} votes, "
        f"group {st.loc[st.src == outer, 'mgroup'].iloc[0]}), preset seed {cfg['seed']}, inner group scheme {scheme}")

    # ---------- splits and checks ----------
    t = time.time()
    groups = inner_groups(st, outer, cfg["seed"], scheme=scheme)
    folds = list(range(cfg["inner_folds_run"]))
    roles = {k: fold_roles(groups, k) for k in range(5)}
    checks = verify_split(groups, roles, outer, st.src.tolist())
    test_rows = np.where(d.src.values == outer)[0]
    json.dump({"outer_test": gid[outer], "inner_group_scheme": scheme,
               "inner_groups": [[gid[s] for s in g] for g in groups],
               "inner_group_rows": [int(st.loc[st.src.isin(g), "rows"].sum()) for g in groups],
               "inner_group_mix": [st.loc[st.src.isin(g), "mgroup"].value_counts().to_dict() for g in groups],
               "inner_group_balance": group_balance(groups, st),
               "folds_run": [k + 1 for k in folds],
               "roles": {str(k + 1): {r: [gid[s] for s in v] for r, v in roles[k].items()} for k in folds}},
              open(os.path.join(out_dir, "split_roles.json"), "w"), indent=2)
    T["splits"] = time.time() - t

    # ---------- training sets, retention, fallback, class support ----------
    t = time.time()
    fold_comps, val_rows, RET, BYSRC, FB, SUP = {}, {}, [], [], [], []
    for k in folds:
        comps, va, ret, bys, fb, sup = build_fold(d, roles[k], k, cfg, outer, log)
        fold_comps[k], val_rows[k] = comps, va
        for r in ret + bys + fb + sup:
            r["outer_test"] = gid[outer]
        RET += ret; BYSRC += bys; FB += fb; SUP += sup
    src_arr = d.src.values
    n_checked = 0
    for k in folds:
        for key, c in fold_comps[k].items():
            spec = {"train_idx": c["train_idx"], "val_idx": val_rows[k], "meta_idx": c.get("meta_idx"), "tag": (k,) + key}
            mode = "mwnet" if key[0] == "W2" else ("train_only" if key[0] in TRAIN_ONLY_ARMS else "standard")
            verify_spec_rows(spec, src_arr, roles[k], outer, mode)
            assert not np.intersect1d(c["train_idx"], test_rows).size and not np.intersect1d(val_rows[k], test_rows).size
            n_checked += 1
    checks.append(f"{n_checked} training sets checked at row level: training rows only from allowed sources, "
                  f"W2, B1t and B2t on training groups only, validation rows only from the validation group, "
                  f"W2 meta rows only from the weighting group, no outer test row anywhere")
    checks.append("rule thresholds, scalers and imputers are fitted inside build_fold and the trainers on training rows only")
    open(os.path.join(out_dir, "separation_checks.txt"), "w").write("PASS\n" + "\n".join(checks) + "\n")
    rdf = pd.DataFrame(RET, columns=list(RET[0]) if RET else ["inner_fold", "rule"])
    rdf.to_csv(os.path.join(out_dir, "retention_components.csv"), index=False)
    bdf = pd.DataFrame(BYSRC, columns=["inner_fold", "rule", "src", "rows", "removed", "outer_test"])
    bdf["group_id"] = bdf.src.map(gid)
    bdf.to_csv(os.path.join(out_dir, "retention_by_source.csv"), index=False)
    pd.DataFrame(FB, columns=["outer_test", "inner_fold", "rule", "arm", "failed_classes", "replaced_by"]).to_csv(
        os.path.join(out_dir, "fallback_log.csv"), index=False)
    pd.DataFrame(SUP).to_csv(os.path.join(out_dir, "class_support.csv"), index=False)
    T["rules_and_controls"] = time.time() - t
    sdf = pd.DataFrame(SUP)
    low = sdf[(sdf.arm == "RULE") & (sdf.min_class < 20)]
    log(f"Separation checks passed ({len(checks)} lines). Retention for {rdf.rule.nunique()} rules over {len(folds)} inner folds, "
        f"{len(FB) // 3} failed rule components, {len(low)} course rule components with a class under 20 training votes")

    # ---------- provenance evidence ----------
    t = time.time()
    dup = cross_source_duplicates(d)
    dup.to_csv(os.path.join(out_dir, "cross_source_duplicates.csv"), index=False)
    T["duplicate_check"] = time.time() - t

    # ---------- MLP arms ----------
    device = pick_device(cfg["device"])
    if device.type == "cuda" and cfg.get("tf32"):
        import torch
        torch.backends.cuda.matmul.allow_tf32 = True
    dt = DataTensors(d, device)
    settings = C.mlp_settings(cfg)
    mcfg = cfg["mlp"]
    arms = cfg["mlp_arms"]
    runs = []  # (arm, rule, run_index)
    for s in range(cfg["main_seeds"]):
        for a in ["A0", "B1", "B2", "B1t", "B2t", "W1", "W2", "W2a", "W2f", "MT"]:
            if a in arms:
                runs.append((a, "-", s))
        if "RULES" in arms:
            for r in cfg["course_rules"]:
                runs.append(("RULE", r, s))
    for r in cfg["course_rules"]:
        for a in ["C1", "C2"]:
            if a in arms:
                for j in range(cfg["control_reps"]):
                    runs.append((a, r, j))
    std_specs, mw_specs, at_specs, ff_specs, replaced = [], [], [], [], []
    for (a, r, j) in runs:
        for k in folds:
            dkey = {"W1": ("A0", "-", 0), "MT": ("A0", "-", 0), "W2a": ("W2", "-", 0),
                    "W2f": ("W2", "-", 0)}.get(
                a, (a, r, j if a in ("C1", "C2") else 0))
            comp = fold_comps[k][dkey]
            for si, stg in enumerate(settings):
                tag = (a, r, j, k, si)
                seed_idx = j % cfg["main_seeds"] if a in ("C1", "C2") else j
                if comp.get("failed"):
                    replaced.append({"tag": tag, "use": ("A0", "-", seed_idx, k, si)})
                    continue
                spec = {"train_idx": comp["train_idx"], "val_idx": val_rows[k], "weights": comp.get("weights"),
                        "lr": stg["lr"], "weight_decay": stg["weight_decay"], "dropout": stg["dropout"],
                        "loss": "gce" if a == "W1" else "ce", "aux": mcfg["aux_lambda"] if a == "MT" else 0.0,
                        "seed": _seed(cfg["seed"], outer, k, si, j), "tag": tag}
                if a in ("W2", "W2a", "W2f"):
                    spec.update({"meta_idx": comp["meta_idx"], "meta_prob": comp["meta_prob"]})
                    {"W2": mw_specs, "W2a": at_specs, "W2f": ff_specs}[a].append(spec)
                else:
                    std_specs.append(spec)
    if replaced and not any(s["tag"][0] == "A0" for s in std_specs):
        raise RuntimeError("fallback needs A0 models")
    log(f"MLP: {len(std_specs)} standard models, {len(mw_specs)} W2 models, {len(at_specs)} W2a models "
        f"and {len(ff_specs)} W2f models on "
        f"{device_report(device)}, {len(replaced)} components replaced by A0")
    VAL, TEST, TIMING, WGROUP, WCURVE = {}, {}, [], [], []
    t = time.time()
    for mode, specs in (("standard", std_specs), ("mwnet", mw_specs), ("mwnet_attn", at_specs),
                        ("mwnet_ff", ff_specs)):
        B = cfg["max_attn_models_per_batch"] if mode == "mwnet_attn" else cfg["max_models_per_batch"]
        for bi in range(0, len(specs), B):
            chunk = specs[bi:bi + B]
            log(f"  {mode} batch {bi // B + 1}: {len(chunk)} models")
            res, state, tim = train_batch(chunk, dt, mcfg, mode=mode, seed=_seed(cfg["seed"], outer, mode, bi), log=log)
            probs = predict(state, dt, test_rows)
            for i, rr in enumerate(res):
                VAL[rr["tag"]] = rr
                TEST[rr["tag"]] = probs[i]
            if mode != "standard":
                grp, cur = weight_diagnostics(state, dt, chunk, mcfg, seed=_seed(cfg["seed"], outer, "diag", bi))
                for row in grp + cur:
                    a_, r_, j_, k_, si_ = row.pop("tag")
                    row.update({"outer_test": gid[outer], "arm": a_, "run": j_, "inner_fold": k_ + 1, "setting": si_})
                WGROUP += grp
                WCURVE += cur
            tim.update({"stage": f"mlp_{mode}", "batch": bi // B + 1,
                        "n_control_models": int(sum(s["tag"][0] in ("C1", "C2") for s in chunk))})
            TIMING.append(tim)
            del state
            log(f"  batch done in {tim['seconds']:.1f}s, {tim['epochs_run']} epochs")
    for rp in replaced:
        VAL[rp["tag"]] = dict(VAL[rp["use"]], tag=rp["tag"], replaced_by=str(rp["use"]))
        TEST[rp["tag"]] = TEST[rp["use"]]
    if WGROUP:
        pd.DataFrame(WGROUP).to_csv(os.path.join(out_dir, "w2_weights_by_group.csv"), index=False)
        pd.DataFrame(WCURVE).to_csv(os.path.join(out_dir, "w2_weight_curve.csv"), index=False)
    T["mlp"] = time.time() - t

    # ---------- tabular panel ----------
    t = time.time()
    tab_val, tab_test = {}, {}
    if cfg["tabular_models"]:
        from joblib import Parallel, delayed
        x = d[C.FIVE].to_numpy(dtype=float)
        yv, sv = d.y.values, d.src.values
        tasks, tab_replaced = [], []
        tab_runs = []
        for a in cfg["tabular_arms"]:
            if a in ("A0", "B1", "B2"):
                tab_runs.append((a, "-", 0))
            elif a == "RULES":
                tab_runs += [("RULE", r, 0) for r in cfg["course_rules"]]
            elif a in ("C1", "C2"):
                tab_runs += [(a, r, j) for r in cfg["course_rules"] for j in range(cfg["control_reps"])]
        for fam in cfg["tabular_models"]:
            sets = {"prior": [0], "logreg": cfg["logreg"]["C"], "lgbm": C.lgbm_settings(cfg)}[fam]
            for (a, r, j) in tab_runs:
                if fam == "lgbm" and a in ("C1", "C2") and not cfg.get("lgbm_controls", True):
                    continue  # A8 ladder rung 3 or 4
                for k in folds:
                    comp = fold_comps[k][(a, r, j)]
                    key = (fam, a, r, j, k)
                    if comp.get("failed"):
                        tab_replaced.append((key, (fam, "A0", "-", 0, k)))
                        continue
                    tasks.append({"key": key, "family": fam, "x": x, "y": yv, "src": sv,
                                  "train_idx": comp["train_idx"], "val_idx": val_rows[k], "test_idx": test_rows,
                                  "weights": comp.get("weights"), "settings": sets,
                                  "max_iter": cfg["logreg"]["max_iter"], "learning_rate": cfg["lgbm"]["learning_rate"],
                                  "max_rounds": cfg["lgbm"]["max_rounds"], "early_stopping": cfg["lgbm"]["early_stopping"],
                                  "seed": _seed(cfg["seed"], outer, k, fam)})
        log(f"Tabular: {len(tasks)} components on {cfg['cpu_workers']} CPU workers, {len(tab_replaced)} replaced by A0")
        fam_t = defaultdict(float)
        for fam in cfg["tabular_models"]:
            ft = [tk for tk in tasks if tk["family"] == fam]
            t1 = time.time()
            outs = Parallel(n_jobs=cfg["cpu_workers"])(delayed(run_component)(tk) for tk in ft)
            fam_t[fam] = time.time() - t1
            for o in outs:
                for rr in o["results"]:
                    tab_val[o["key"] + (rr["setting"],)] = {"val_brier": rr["val_brier"], "extra": rr["extra"]}
                    tab_test[o["key"] + (rr["setting"],)] = rr["test_prob"]
            TIMING.append({"stage": f"tabular_{fam}", "n_models": len(ft), "seconds": fam_t[fam],
                           "n_control_models": int(sum(tk["key"][1] in ("C1", "C2") for tk in ft))})
            log(f"  {fam}: {len(ft)} components in {fam_t[fam]:.1f}s")
        for key, use in tab_replaced:
            nset = len({"prior": [0], "logreg": cfg["logreg"]["C"], "lgbm": C.lgbm_settings(cfg)}[key[0]])
            for s in range(nset):
                tab_val[key + (s,)] = dict(tab_val[use + (s,)], replaced_by=str(use))
                tab_test[key + (s,)] = tab_test[use + (s,)]
    T["tabular"] = time.time() - t

    # ---------- selection on inner validation and sealed outer ensembles ----------
    rows, sel, sealed = [], [], {}
    for tag, rr in VAL.items():
        a, r, j, k, si = tag
        rows.append({"family": "mlp", "arm": a, "rule": r, "run": j, "inner_fold": k + 1, "setting": si,
                     **settings[si], "best_val_brier": rr["best_val_brier"], "best_epoch": rr["best_epoch"],
                     "n_train": rr["n_train"], "replaced_by": rr.get("replaced_by", "")})
    for key, rr in tab_val.items():
        fam, a, r, j, k, s = key
        rows.append({"family": fam, "arm": a, "rule": r, "run": j, "inner_fold": k + 1, "setting": s,
                     "best_val_brier": rr["val_brier"], "extra": json.dumps(rr["extra"]), "replaced_by": rr.get("replaced_by", "")})
    iv = pd.DataFrame(rows)
    iv.to_csv(os.path.join(out_dir, "inner_validation.csv"), index=False)
    for (fam, a, r, j), g in iv.groupby(["family", "arm", "rule", "run"]):
        m = g.groupby("setting").best_val_brier.mean()
        nf = g.groupby("setting").inner_fold.nunique()
        assert (nf == len(folds)).all(), f"missing inner folds for {(fam, a, r, j)}"
        sbest = int(m.idxmin())
        sel.append({"family": fam, "arm": a, "rule": r, "run": j, "setting": sbest, "mean_val_brier": float(m.min()),
                    "n_replaced_components": int((g[g.setting == sbest].replaced_by != "").sum())})
        if fam == "mlp":
            probs = np.mean([TEST[(a, r, j, k, sbest)] for k in folds], axis=0)
        else:
            probs = np.mean([tab_test[(fam, a, r, j, k, sbest)] for k in folds], axis=0)
        sealed[f"{fam}|{a}|{r}|{j}"] = probs.astype(np.float32)
    seldf = pd.DataFrame(sel)
    seldf.to_csv(os.path.join(out_dir, "selection.csv"), index=False)
    bal_rows = []
    for comparator, pair in (("four_group", ["B1", "B2"]), ("three_group", ["B1t", "B2t"])):
        m = seldf[(seldf.family == "mlp") & seldf.arm.isin(pair)]
        if len(m):
            b = m.loc[m.groupby("run").mean_val_brier.idxmin(), ["run", "arm", "mean_val_brier"]].copy()
            b["comparator"] = comparator
            bal_rows.append(b)
    if bal_rows:
        pd.concat(bal_rows).rename(columns={"arm": "balancing_choice"})[
            ["comparator", "run", "balancing_choice", "mean_val_brier"]].to_csv(
            os.path.join(out_dir, "balancing_choice.csv"), index=False)

    npz = os.path.join(out_dir, "outer_test_sealed.npz")
    np.savez_compressed(npz, **sealed)
    seal = {"outer_test": gid[outer], "n_test_votes": int(len(test_rows)), "n_ensembles": len(sealed),
            "sha256": hashlib.sha256(open(npz, "rb").read()).hexdigest(),
            "note": "Not scored. Open only after the code is frozen (doc 16 A9)."}
    if cfg.get("open_outer"):
        yt, stt = d.y.values[test_rows], d.src.values[test_rows]
        strong = d.strong.values[test_rows]
        opened = []
        for kname, p in sealed.items():
            opened.append({"ensemble": kname, "brier": float(brier_rows(p, yt).mean()), "logloss": float(logloss_rows(p, yt).mean()),
                           "strong_logloss": float(logloss_rows(p[strong], yt[strong]).mean()) if strong.any() else np.nan})
        pd.DataFrame(opened).to_csv(os.path.join(out_dir, "outer_test_OPENED.csv"), index=False)
        seal["note"] = "OPENED with --open-outer. Do not use this source for confirmatory analysis."
    json.dump(seal, open(os.path.join(out_dir, "outer_test_sealed.json"), "w"), indent=2)

    # ---------- timing and manifest ----------
    T["total"] = time.time() - t_all
    pd.DataFrame(TIMING).to_csv(os.path.join(out_dir, "timing.csv"), index=False)
    import sklearn, torch
    try:
        import lightgbm
        lightgbm_version = lightgbm.__version__
    except ImportError:
        if cfg["tabular_models"]:
            raise
        lightgbm_version = None
    json.dump({"stages_seconds": T, "n_mlp_models": len(std_specs) + len(mw_specs) + len(at_specs) + len(ff_specs),
               "n_mlp_standard": len(std_specs), "n_mlp_w2": len(mw_specs), "n_mlp_w2a": len(at_specs),
               "n_mlp_w2f": len(ff_specs),
               "n_mlp_control": int(sum(s["tag"][0] in ("C1", "C2") for s in std_specs)),
               "n_mlp_replaced": len(replaced), "n_tabular_components": len(tab_val),
               "inner_folds_run": len(folds), "control_reps": cfg["control_reps"],
               "dev_rows": int(np.isin(d.src.values, [s for g in groups for s in g]).sum()),
               "test_rows": int(len(test_rows))}, open(os.path.join(out_dir, "timing.json"), "w"), indent=2)
    json.dump({"config": cfg, "data": data_info, "outer_test": gid[outer], "device": device_report(device),
               "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                            "torch": torch.__version__, "lightgbm": lightgbm_version, "sklearn": sklearn.__version__},
               "platform": platform.platform(), "cpu_count": os.cpu_count()},
              open(os.path.join(out_dir, "manifest.json"), "w"), indent=2, default=str)
    log(f"Done in {T['total']:.1f}s. Stages {json.dumps({k: round(v, 1) for k, v in T.items()})}")
    return T
