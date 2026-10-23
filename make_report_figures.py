"""Print sized versions of the report figures, redrawn from the run outputs (no new modelling).

The scorer's figures are sized for a screen. In a 5.5 inch report column they shrink to 3 to 4 pt text. These
versions are drawn at the size they are printed, with 7 to 9 pt text and no title (the LaTeX caption has it).

  paired_report.png     per source A0 minus arm Brier for the MLP arms   (print at 0.55 of the text width)
  weights_report.png    learned weight by loss and by vote group          (print at the full text width)
  baseline_report.png   random split accuracy and confusion matrix        (print at the full text width)

The confusion matrix is read from baseline.json when present. Older baseline.json files do not store it, and
then the forest is refitted with the same seed, settings and split, which reproduces the same predictions.

Usage: python make_report_figures.py --data data --runs runs --out figures_report"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

INK, INK2, GRID, BLUE, ORANGE, GREY = "#0b0b0b", "#52514e", "#e4e3de", "#2a78d6", "#eb6834", "#8a8984"
ARMS = ["R0", "R6", "R5", "N2", "B1", "B2", "BAL", "B1t", "B2t", "BALt", "W1", "W2", "W2a", "MT"]
BREAKS = {"B1", "W1"}


def style(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=7.5, length=0)


def paired(runs, out, delta):
    import matplotlib.pyplot as plt
    from cleanstudy.stats import bootstrap_ci
    p = pd.read_csv(os.path.join(runs, "dev_scored", "dev_per_source.csv"))
    w = p[p.family == "mlp"].pivot_table(index="group_id", columns="arm_label", values="brier")
    arms = [a for a in ARMS if f"mlp {a}" in w]
    d = {a: (w["mlp A0"] - w[f"mlp {a}"]).dropna() for a in arms}
    near = [v for v in d.values() if abs(v.mean()) <= 5 * delta]
    span = max([3 * delta] + [float(np.abs(v).max()) for v in near]) * 1.12
    fig, ax = plt.subplots(figsize=(3.4, 3.05), dpi=300)
    for i, a in enumerate(arms):
        v = d[a]
        if abs(v.mean()) > 5 * delta:
            edge = -span if v.mean() < 0 else span
            ax.annotate("", xy=(edge, i), xytext=(edge * 0.62, i), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.2))
            ax.text(edge * 0.60, i, f" mean {v.mean():+.3f}, off scale", color=ORANGE, fontsize=7.5,
                    ha="left" if edge < 0 else "right", va="center")
            continue
        ax.scatter(v.values, np.full(len(v), i), s=7, color=GREY, linewidths=0, zorder=2)
        lo, hi = bootstrap_ci(v.values)
        ax.plot([lo, hi], [i, i], color=BLUE, lw=1.6, solid_capstyle="round", zorder=3)
        ax.scatter([v.mean()], [i], s=22, color=BLUE, edgecolors="white", linewidths=0.8, zorder=4)
        if a in BREAKS:
            ax.axhline(i - 0.5, color=GRID, lw=0.6, zorder=0)
    ax.axvspan(-delta, delta, color=GRID, alpha=0.55, lw=0, zorder=0)
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    ax.set_xlim(-span, span)
    ax.set_ylim(len(arms) - 0.4, -0.6)
    ax.set_yticks(range(len(arms)), arms, fontsize=8.5, color=INK)
    ax.set_xlabel("A0 Brier minus arm Brier (positive = arm better)", fontsize=8, color=INK2)
    style(ax)
    ax.tick_params(labelsize=8)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "paired_report.png"), facecolor="white")
    plt.close(fig)


def weights(runs, out):
    import matplotlib.pyplot as plt
    grp, cur = [], []
    for f in sorted(glob.glob(os.path.join(runs, "dev", "G*"))):
        sel = pd.read_csv(os.path.join(f, "selection.csv"))
        sel = sel[sel.family == "mlp"][["arm", "run", "setting"]]
        for name, bucket in (("w2_weights_by_group.csv", grp), ("w2_weight_curve.csv", cur)):
            path = os.path.join(f, name)
            if os.path.exists(path):
                bucket.append(pd.read_csv(path).merge(sel, on=["arm", "run", "setting"]))
    if not grp:
        return
    grp, cur = pd.concat(grp), pd.concat(cur)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.15), dpi=300, gridspec_kw={"width_ratios": [1, 1.15]})
    colors = {"W2": BLUE, "W2a": ORANGE}
    tr = cur[cur.kind == "training_rows"]
    top = 1.0
    for arm, c in colors.items():
        t = tr[tr.arm == arm]
        t = t.assign(w=t.mean_weight * t.n).groupby(["loss_lo", "loss_hi"])[["w", "n"]].sum().reset_index()
        mid = np.where(np.isinf(t.loss_hi), t.loss_lo + 0.5, (t.loss_lo + t.loss_hi) / 2)
        a1.plot(mid, t.w / t.n, color=c, lw=1.4, marker="o", ms=3, label=arm)
        top = max(top, float((t.w / t.n).max()))
    a1.axhline(1, color=INK2, lw=0.6)
    a1.set_xlabel("Training vote loss (nats), binned", fontsize=7.5, color=INK2)
    a1.set_ylabel("Mean weight (1 = average)", fontsize=7.5, color=INK2)
    a1.set_title("By training loss", loc="left", fontsize=8.5, color=INK)
    a1.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    a1.set_ylim(top=top + 0.22)
    g = grp.assign(w=grp.mean_weight * grp.n).groupby(["arm", "class", "strong_sensation"])[["w", "n"]].sum().reset_index()
    g["mw"] = g.w / g.n
    keys = [(c, s) for c in range(3) for s in (False, True)]
    x = np.arange(len(keys))
    for k, (arm, c) in enumerate(colors.items()):
        gg = g[g.arm == arm].set_index(["class", "strong_sensation"]).reindex(keys)
        xs = x + (k - 0.5) * 0.34
        a2.vlines(xs, 1, gg.mw.values, color=c, lw=1.6)
        a2.scatter(xs, gg.mw.values, s=12, color=c, zorder=3)
    a2.axhline(1, color=INK2, lw=0.6)
    names = {0: "cooler", 1: "no chg", 2: "warmer"}
    a2.set_xticks(x, [f"{names[c]}\n{'strong' if s else 'other'}" for c, s in keys], fontsize=7, color=INK)
    a2.set_title("By vote group", loc="left", fontsize=8.5, color=INK)
    for ax in (a1, a2):
        style(ax, "y")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(os.path.join(out, "weights_report.png"), facecolor="white")
    plt.close(fig)


def confusion(runs, data, base):
    if "confusion_matrix" in base.get("random_split", {}):
        return np.array(base["random_split"]["confusion_matrix"])
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import train_test_split
    import reproduce_baseline as rb
    from cleanstudy.data import load_primary, source_table
    d, _ = load_primary(data)
    df = rb.cohort(data, source_table(d))
    X, y = rb.design(df).values, df.y.values
    itr, ite = train_test_split(np.arange(len(df)), test_size=0.3, stratify=y, random_state=rb.SEED)
    rf = RandomForestClassifier(n_estimators=300, random_state=rb.SEED, n_jobs=-1, **base["best_params"]).fit(X[itr], y[itr])
    p = rb.proba(rf, X[ite])
    acc = float((p.argmax(1) == y[ite]).mean())
    assert abs(acc - base["random_split"]["accuracy"]) < 1e-9, "refit does not reproduce the stored accuracy"
    return confusion_matrix(y[ite], p.argmax(1), labels=[0, 1, 2])


def baseline(runs, data, out):
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    base = json.load(open(os.path.join(runs, "baseline", "baseline.json")))
    cm = confusion(runs, data, base)
    rows = [("Majority class", base["random_split"]["majority_accuracy"], GREY),
            ("Random forest", base["random_split"]["accuracy"], BLUE)]
    if "random_split_ros" in base:
        rows.append(("Random forest, oversampled", base["random_split_ros"]["accuracy"], BLUE))
    loso = base.get("dev_loso")
    held = pd.read_csv(os.path.join(runs, "baseline", "baseline_dev_loso.csv"))
    held = held[held.n > 0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.0), dpi=300, gridspec_kw={"width_ratios": [1.5, 1]})
    labels = [r[0] for r in rows] + [f"Forest, {g} held out" for g in held.group_id]
    vals = [r[1] for r in rows] + list(held.accuracy)
    cols = [r[2] for r in rows] + [ORANGE] * len(held)
    for i, (v, c) in enumerate(zip(vals, cols)):
        a1.plot([0, v], [i, i], color=GRID, lw=1.6, zorder=1)
        a1.scatter([v], [i], s=22, color=c, zorder=3)
        a1.text(v - 0.035, i, f"{v:.1%}", va="center", ha="right", fontsize=7, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
    a1.axvline(base["paper"]["accuracy"], color=INK2, lw=0.6, ls=(0, (3, 3)))
    a1.text(base["paper"]["accuracy"], -0.75, f"paper {base['paper']['accuracy']:.1%}", fontsize=6.5, color=INK2, ha="center")
    a1.set_yticks(range(len(labels)), labels, fontsize=7.5, color=INK)
    a1.set_ylim(len(labels) - 0.4, -1.1)
    a1.set_xlim(0, 1)
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a1.set_xlabel("Accuracy on thermal preference", fontsize=7.5, color=INK2)
    style(a1)
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    a2.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            a2.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if share[i, j] > 0.55 else INK)
    cls = ["cooler", "no chg", "warmer"]
    a2.set_xticks(range(3), cls, fontsize=7, color=INK)
    a2.set_yticks(range(3), cls, fontsize=7, color=INK)
    a2.set_xlabel("Predicted", fontsize=7.5, color=INK2)
    a2.set_ylabel("Observed", fontsize=7.5, color=INK2)
    a2.tick_params(length=0)
    for s in a2.spines.values():
        s.set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(os.path.join(out, "baseline_report.png"), facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures_report")
    ap.add_argument("--delta", type=float, default=0.010)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(a.out, exist_ok=True)
    paired(a.runs, a.out, a.delta)
    weights(a.runs, a.out)
    baseline(a.runs, a.data, a.out)
    print(f"Written to {a.out}")


if __name__ == "__main__":
    main()
