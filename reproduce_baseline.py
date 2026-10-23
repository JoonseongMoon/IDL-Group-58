"""Midterm baseline reproduction. Haghirad et al. (2024), random forest on thermal preference (doc 16 A11).

Cohort. Every DB II v2.1.0 row with a thermal preference vote and all twelve inputs recorded (ta, rh, vel, clo,
met, age, gender, t_out_monthly, season, climate, building_type, cooling_type). This gives 18,532 rows against the
paper's 17,814. The difference is expected, because v2.1 merges the paper's MV cooling type into mixed mode, so
those rows cannot be dropped as the paper did. The paper reports 72.4% accuracy on a random 70/30 split.

Part 1, the reproduction. Random stratified 70/30 split, categoricals one hot, random forest with 300 trees,
max_depth in {None, 20} and min_samples_leaf in {1, 5} chosen by 5 fold CV accuracy on the 70%. Reports accuracy,
macro and weighted F1, Brier, log loss and the majority class baseline. --ros adds a variant with random
oversampling of the training part only. --leak-check adds the paper's possible ordering, oversampling before the
split, so duplicated votes reach the test part. It is a diagnostic for the gap to 72.4%, never a result.

Part 2, the point of the study. The same model and settings, trained on every other source and tested on one
held out source, for each development source present in the cohort. Only development sources are ever held
out, so no confirmatory source is scored. Confirmatory sources only appear in training, as they do in the
development splits.

Usage: python reproduce_baseline.py --data data --dev-pool dev_pool.json --out runs/baseline [--ros] [--jobs 8]"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from cleanstudy.config import CLASSES
from cleanstudy.data import FILES, load_primary, source_table
from cleanstudy.devpool import load_dev_pool
from cleanstudy.metrics import brier_rows, logloss_rows

NUM = ["ta", "rh", "vel", "clo", "met", "age", "t_out_monthly"]
CAT = ["gender", "season", "climate", "building_type", "cooling_type"]
PAPER = {"rows": 17814, "accuracy": 0.724, "class_counts": {"cooler": 4939, "no change": 10002, "warmer": 2873}}
SEED = 20261022
INK, INK2, GRID, BLUE, ORANGE, GREY = "#0b0b0b", "#52514e", "#e4e3de", "#2a78d6", "#eb6834", "#8a8984"


def cohort(data_dir, st):
    m = pd.read_csv(os.path.join(data_dir, FILES[0]), low_memory=False)
    meta = pd.read_csv(os.path.join(data_dir, FILES[1]))
    df = m.merge(meta, on="building_id", how="left", suffixes=("", "_meta"))
    df = df[df.thermal_preference.notna()]
    df = df[df[NUM + CAT].notna().all(axis=1)].copy()
    df["y"] = df.thermal_preference.map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    df["group_id"] = df.publication.map(dict(zip(st.publication, st.group_id)))  # NaN outside the 45 sources
    return df.reset_index(drop=True)


def design(df, columns=None):
    x = pd.get_dummies(df[NUM + CAT], columns=CAT, dtype=float)
    return x.reindex(columns=columns, fill_value=0.0) if columns is not None else x


def ros(x, y, seed):
    rng = np.random.default_rng(seed)
    n = np.bincount(y).max()
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), n, replace=True) for c in np.unique(y)])
    return x[idx], y[idx]


def scores(p, y, majority):
    pred = p.argmax(1)
    return {"n": int(len(y)), "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0),
            "weighted_f1": f1_score(y, pred, average="weighted", labels=[0, 1, 2], zero_division=0),
            "brier": float(brier_rows(p, y).mean()), "logloss": float(logloss_rows(p, y).mean()),
            "majority_accuracy": float((y == majority).mean())}


def proba(rf, x):
    p = np.zeros((len(x), 3))
    p[:, rf.classes_] = rf.predict_proba(x)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dev-pool", default="dev_pool.json")
    ap.add_argument("--out", default=os.path.join("runs", "baseline"))
    ap.add_argument("--ros", action="store_true", help="also fit with random oversampling of the training part")
    ap.add_argument("--leak-check", action="store_true", help="also oversample before the split (diagnostic only)")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--trees", type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d, _ = load_primary(a.data)
    st = source_table(d)
    pool = load_dev_pool(a.dev_pool, st)
    df = cohort(a.data, st)
    print(f"Cohort {len(df)} rows (paper {PAPER['rows']}), {df.publication.nunique()} publications")
    x_all = design(df)
    cols = list(x_all.columns)
    X, y = x_all.values, df.y.values
    itr, ite = train_test_split(np.arange(len(df)), test_size=0.3, stratify=y, random_state=SEED)
    grid = GridSearchCV(RandomForestClassifier(n_estimators=a.trees, random_state=SEED, n_jobs=a.jobs),
                        {"max_depth": [None, 20], "min_samples_leaf": [1, 5]}, scoring="accuracy",
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=1)
    grid.fit(X[itr], y[itr])
    best = grid.best_params_
    majority = int(np.bincount(y[itr]).argmax())
    variants = {"random_split": proba(grid.best_estimator_, X[ite])}
    if a.ros:
        xr, yr = ros(X[itr], y[itr], SEED)
        rf = RandomForestClassifier(n_estimators=a.trees, random_state=SEED, n_jobs=a.jobs, **best).fit(xr, yr)
        variants["random_split_ros"] = proba(rf, X[ite])
    if a.leak_check:
        xl, yl = ros(X, y, SEED)
        ltr, lte = train_test_split(np.arange(len(yl)), test_size=0.3, stratify=yl, random_state=SEED)
        rf = RandomForestClassifier(n_estimators=a.trees, random_state=SEED, n_jobs=a.jobs, **best).fit(xl[ltr], yl[ltr])
        variants["leaky_ros_before_split_diagnostic"] = (proba(rf, xl[lte]), yl[lte])
    res = {"cohort_rows": int(len(df)), "paper": PAPER, "best_params": best,
           "cv_accuracy": float(grid.best_score_),
           "class_counts": dict(zip(CLASSES, np.bincount(y, minlength=3).tolist())),
           "cohort_sources": {g: int(n) for g, n in df.group_id.value_counts().items()},
           "dev_sources_in_cohort": sorted(set(df.group_id.dropna()) & set(pool["group_ids"])),
           "features": NUM + CAT, "one_hot_columns": len(cols)}
    for k, p in variants.items():
        p, yt = p if isinstance(p, tuple) else (p, y[ite])
        res[k] = scores(p, yt, majority)
        print(f"{k}: accuracy {res[k]['accuracy']:.3f} (paper {PAPER['accuracy']}), macro F1 {res[k]['macro_f1']:.3f}, "
              f"Brier {res[k]['brier']:.4f}, majority {res[k]['majority_accuracy']:.3f}")

    rows = []
    gid = dict(zip(st.src, st.group_id))
    for s in pool["src"]:
        g = gid[s]
        te = (df.group_id == g).values
        if te.sum() == 0:
            rows.append({"group_id": g, "n": 0, "note": "no complete case rows for the twelve inputs"})
            continue
        rf = RandomForestClassifier(n_estimators=a.trees, random_state=SEED, n_jobs=a.jobs, **best).fit(X[~te], y[~te])
        maj = int(np.bincount(y[~te]).argmax())
        rows.append({"group_id": g, **scores(proba(rf, X[te]), y[te], maj),
                     "mgroup": st.set_index("group_id").mgroup[g], "note": ""})
        print(f"leave out {g}: n {te.sum()}, accuracy {rows[-1]['accuracy']:.3f}, Brier {rows[-1]['brier']:.4f}")
    loso = pd.DataFrame(rows)
    loso.to_csv(os.path.join(a.out, "baseline_dev_loso.csv"), index=False)
    ok = loso[loso.n > 0]
    if len(ok):
        res["dev_loso"] = {"sources_scored": int(len(ok)), "sources_without_rows": loso[loso.n == 0].group_id.tolist(),
                           "accuracy_source_avg": float(ok.accuracy.mean()), "brier_source_avg": float(ok.brier.mean()),
                           "macro_f1_source_avg": float(ok.macro_f1.mean()),
                           "accuracy_vote_weighted": float(np.average(ok.accuracy, weights=ok.n)),
                           "label": "development sources only, not confirmatory"}
    json.dump(res, open(os.path.join(a.out, "baseline.json"), "w"), indent=2, default=float)
    pd.DataFrame([{"evaluation": k, **res[k]} for k in variants]).to_csv(os.path.join(a.out, "baseline_random_split.csv"),
                                                                         index=False)
    if len(ok):
        plot(res, ok, a.out)
    print(f"Written to {a.out}")


def plot(res, ok, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    ok = ok.sort_values("accuracy")
    fig, ax = plt.subplots(figsize=(7.2, 0.38 * len(ok) + 2.0), dpi=200)
    yy = np.arange(len(ok))
    ax.scatter(ok.majority_accuracy, yy, s=26, facecolors="white", edgecolors=GREY, linewidths=1.2, zorder=2,
               label="majority class, same source")
    ax.scatter(ok.accuracy, yy, s=46, color=BLUE, edgecolors="white", linewidths=1.2, zorder=3,
               label="random forest, source held out")
    r = res["random_split"]["accuracy"]
    ax.axvline(r, color=ORANGE, linewidth=2, zorder=1)
    ax.text(r, len(ok) - 0.3, f" random 70/30 split {r:.1%}", color=ORANGE, fontsize=8.5, va="bottom")
    ax.axvline(PAPER["accuracy"], color=INK2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    ax.text(PAPER["accuracy"], -0.9, f"paper {PAPER['accuracy']:.1%} ", color=INK2, fontsize=8, ha="right", va="top")
    ax.set_yticks(yy, [f"{g} ({n:,} votes)" for g, n in zip(ok.group_id, ok.n)], color=INK, fontsize=9)
    ax.set_xlabel("Accuracy on thermal preference", color=INK2, fontsize=9)
    ax.set_title("Haghirad et al. 2024 baseline. Random split against unseen development sources", loc="left",
                 color=INK, fontsize=10.5, pad=22)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.3,
              borderaxespad=0.2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.set_ylim(-1.4, len(ok) + 0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "random_vs_loso.png"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
