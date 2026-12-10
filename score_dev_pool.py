"""Score the development pool runs for the midterm report (doc 16 sections 5, 10 and A11).

Opens the sealed outer predictions of development sources only. A folder whose outer test is not in the
development pool stops the script before anything is scored. Every output is labelled as development, so none
of it is a confirmatory result and none of it may be pooled with the confirmatory run.

Outputs in --out
  dev_per_source.csv       every arm on every development source (mean over the arm's runs, A2)
  dev_summary.csv          per arm source averaged and vote weighted Brier, log loss, accuracy, macro F1, ECE,
                           Brier skill over the class prior, difference from the same family's A0, sources better
  dev_contrasts.csv        the protocol contrasts on the development sources, with the per source SD and the
                           interval half width it implies for the confirmatory sources against delta (gate 5)
  dev_paired_differences.png   per source A0 minus arm for the MLP arms, with the +-delta band
  w2_weights.png           learned weight by loss and by vote group for W2, W2f and W2a, when logged
  dev_report.md            the numbers above in plain text for the report

Usage: python score_dev_pool.py --data data --dev-pool dev_pool.json --runs runs/dev --out runs/dev_scored"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from cleanstudy import config as C
from cleanstudy.data import load_primary, source_table
from cleanstudy.devpool import describe, load_dev_pool
from cleanstudy.metrics import score_block
from cleanstudy.stats import bootstrap_ci

INK, INK2, GRID, BLUE, ORANGE, GREY = "#0b0b0b", "#52514e", "#e4e3de", "#2a78d6", "#eb6834", "#8a8984"
METRICS = ["brier", "logloss", "accuracy", "macro_f1", "ece", "strong_logloss"]


def label(fam, arm, rule):
    if arm == "RULE":
        return f"{fam} {rule}"
    if arm in ("C1", "C2"):
        return f"{fam} {arm}({rule})"
    return f"{fam} {arm}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dev-pool", default="dev_pool.json")
    ap.add_argument("--runs", default=os.path.join("runs", "dev"))
    ap.add_argument("--out", default=os.path.join("runs", "dev_scored"))
    ap.add_argument("--delta", type=float, default=0.010)
    ap.add_argument("--m-B", type=float, default=0.005)
    ap.add_argument("--m-L", type=float, default=0.010)
    ap.add_argument("--min-strong", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d, _ = load_primary(a.data)
    st = source_table(d)
    pool = load_dev_pool(a.dev_pool, st)
    dev = set(pool["group_ids"])
    conf = st[~st.group_id.isin(dev)]
    n_strong_src = d.groupby("group_id").strong.sum()
    n_proj = {"all": len(conf), "F": int((conf.mgroup == "F").sum()),
              "strong": int((n_strong_src.reindex(conf.group_id) >= a.min_strong).sum())}
    all_dirs = sorted(glob.glob(os.path.join(a.runs, "G*")))
    folders = [f for f in all_dirs if os.path.exists(os.path.join(f, "outer_test_sealed.json"))]
    unfinished = sorted(set(all_dirs) - set(folders))
    if unfinished:
        print(f"Not finished yet, left out: {[os.path.basename(f) for f in unfinished]}")
    seals = {f: json.load(open(os.path.join(f, "outer_test_sealed.json")))["outer_test"] for f in folders}
    bad = sorted(g for g in seals.values() if g not in dev)
    if bad:
        raise SystemExit(f"Refusing to score. {a.runs} holds outer tests that are not development sources: {bad}")
    if not folders:
        raise SystemExit(f"No finished development runs in {a.runs}. Run run_dev_pool.py first")

    rows, choice = [], []
    for f, g in seals.items():
        sub = d[d.group_id == g]
        z = np.load(os.path.join(f, "outer_test_sealed.npz"))
        for key in z.files:
            fam, arm, rule, run = key.split("|")
            rows.append({"group_id": g, "mgroup": sub.mgroup.iloc[0], "family": fam, "arm": arm, "rule": rule, "run": int(run),
                         **score_block(z[key], sub.y.values, sub.strong.values)})
        bfile = os.path.join(f, "balancing_choice.csv")
        if os.path.exists(bfile):
            b = pd.read_csv(bfile)
            b["group_id"] = g
            choice.append(b)
    runs = pd.DataFrame(rows)
    per = runs.groupby(["group_id", "mgroup", "family", "arm", "rule"])[METRICS + ["n_votes", "n_strong"]].mean().reset_index()
    if choice:  # balancing chosen on inner validation, as for H2 and H2m
        ch = pd.concat(choice)
        for comp, name in (("four_group", "BAL"), ("three_group", "BALt")):
            c = ch[ch.comparator == comp] if "comparator" in ch else ch
            if not len(c):
                continue
            m = c.merge(runs[runs.family == "mlp"], left_on=["group_id", "run", "balancing_choice"],
                        right_on=["group_id", "run", "arm"])
            if len(m):
                agg = m.groupby(["group_id", "mgroup"])[METRICS + ["n_votes", "n_strong"]].mean().reset_index()
                agg[["family", "arm", "rule"]] = ["mlp", name, "-"]
                per = pd.concat([per, agg], ignore_index=True)
    per["arm_label"] = [label(f, ar, r) for f, ar, r in zip(per.family, per.arm, per.rule)]
    per.to_csv(os.path.join(a.out, "dev_per_source.csv"), index=False)

    wide = per.pivot_table(index="group_id", columns="arm_label", values="brier")
    prior = wide.get("prior A0")
    summ = []
    for lab, g in per.groupby("arm_label"):
        fam = g.family.iloc[0]
        base = wide.get(f"{fam} A0")
        diff = (base - wide[lab]).dropna() if base is not None and lab != f"{fam} A0" else pd.Series(dtype=float)
        summ.append({"arm": lab, "sources": int(g.group_id.nunique()), "brier_source_avg": g.brier.mean(),
                     "brier_vote_weighted": np.average(g.brier, weights=g.n_votes), "logloss": g.logloss.mean(),
                     "accuracy": g.accuracy.mean(), "macro_f1": g.macro_f1.mean(), "ece": g.ece.mean(),
                     "brier_skill_vs_prior": (prior - wide[lab]).mean() if prior is not None else np.nan,
                     "a0_minus_arm": diff.mean() if len(diff) else np.nan,
                     "sources_better_than_a0": int((diff > 0).sum()) if len(diff) else np.nan})
    summ = pd.DataFrame(summ).sort_values("brier_source_avg")
    summ["sources_better_than_a0"] = summ.sources_better_than_a0.astype("Int64")
    summ.to_csv(os.path.join(a.out, "dev_summary.csv"), index=False)

    # protocol contrasts on the development sources, and gate 5 in numbers
    def col(lab, metric="brier"):
        return per[per.arm_label == lab].set_index("group_id")[metric]
    con = []

    def add(name, x, y, positive, margin_name="delta", margin=a.delta, n_c=n_proj["all"], note=""):
        dd = (x - y).dropna()
        if len(dd) < 2:
            return
        sd = dd.std(ddof=1)
        se = sd / np.sqrt(n_c)
        lo, hi = bootstrap_ci(dd.values)
        con.append({"contrast": name, "positive_means": positive, "dev_sources": len(dd), "mean": dd.mean(),
                    "sd_per_source": sd, "dev_ci_pointwise": f"[{lo:.4f}, {hi:.4f}]",
                    "sources_positive": int((dd > 0).sum()), "confirmatory_sources": n_c,
                    "projected_half_width_95": 1.96 * se, "margin": f"{margin_name} = {margin}",
                    "half_width_over_margin": 1.96 * se / margin, "note": note})
    for fam in ["mlp", "logreg", "lgbm"]:
        for r in C.PROTOCOL["course_rules"]:
            add(f"H1a {fam} A0 - {r}", col(f"{fam} A0"), col(f"{fam} {r}"), f"{r} better than A0")
            add(f"H1b {fam} C2 - {r}", col(f"{fam} C2({r})"), col(f"{fam} {r}"), f"{r} better than its C2 control")
            add(f"C1 {fam} C1 - {r}", col(f"{fam} C1({r})"), col(f"{fam} {r}"), f"{r} better than its C1 control",
                note="pointwise only in the protocol")
    add("H2 BAL - W2 (Brier)", col("mlp BAL"), col("mlp W2"), "W2 better than balancing")
    strong_ok = set(n_strong_src[n_strong_src >= a.min_strong].index)
    add("H2 BAL - W2 (strong sensation log loss)", col("mlp BAL", "strong_logloss")[lambda s: s.index.isin(strong_ok)],
        col("mlp W2", "strong_logloss"), "W2 better than balancing", "m_L", a.m_L, n_proj["strong"],
        f"noninferiority, sources with at least {a.min_strong} strong sensation votes")
    add("H2m BALt - W2 (Brier)", col("mlp BALt"), col("mlp W2"), "W2 better than three group balancing",
        note="pointwise only in the protocol")
    add("Secondary, BAL - W2a (Brier)", col("mlp BAL"), col("mlp W2a"), "W2a better than balancing",
        note="secondary, pointwise only (A12)")
    add("Secondary, W2 - W2f (Brier)", col("mlp W2"), col("mlp W2f"), "the 14 vote features help (W2f better than W2)",
        note="secondary, pointwise only (A12)")
    add("Secondary, W2f - W2a (Brier)", col("mlp W2f"), col("mlp W2a"), "attention helps (W2a better than W2f)",
        note="secondary, pointwise only (A12)")
    add("Secondary, W2 - W2a (Brier)", col("mlp W2"), col("mlp W2a"), "W2a better than W2", note="secondary, pointwise only (A12)")
    fdev = set(st[st.mgroup == "F"].group_id) & dev
    add("H3 R0 - A0, F sources", col("mlp R0")[lambda s: s.index.isin(fdev)], col("mlp A0"),
        "A0 better than R0", "m_B", a.m_B, n_proj["F"], "noninferiority then superiority")
    con = pd.DataFrame(con)
    con.to_csv(os.path.join(a.out, "dev_contrasts.csv"), index=False)

    figs = plot_paired(per, wide, a.delta, a.out) + plot_weights(folders, a.out)
    write_report(pool, st, summ, con, n_proj, a, figs)
    print(describe(pool, st))
    print(f"\nDevelopment results only, not confirmatory. Written to {a.out}")
    print(summ[["arm", "sources", "brier_source_avg", "brier_skill_vs_prior", "a0_minus_arm", "sources_better_than_a0"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def _style(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)


ARM_ORDER = ["R0", "R6", "R5", "N2", "B1", "B2", "BAL", "B1t", "B2t", "BALt", "W1", "W2", "W2f", "W2a", "MT"]
ARM_GROUP = {"R0": "cleaning rules", "B1": "source balancing", "W1": "loss and weighting"}


def plot_paired(per, wide, delta, out):
    """Per source A0 minus arm for the MLP arms, in protocol order. The axis is zoomed to the arms whose mean lies
    within five delta, and an arm beyond that (N2 so far) is marked at the edge with its mean written out, so
    one large harm does not squeeze every other arm into the delta band."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if "mlp A0" not in wide:
        return []
    have = {l.replace("mlp ", "") for l in per[per.family == "mlp"].arm_label.unique()}
    arms = [a for a in ARM_ORDER if a in have] + sorted(have - set(ARM_ORDER) - {"A0"} - {a for a in have if "(" in a})
    if not arms:
        return []
    diffs = {a: (wide["mlp A0"] - wide[f"mlp {a}"]).dropna() for a in arms}
    near = [d for d in diffs.values() if len(d) and abs(d.mean()) <= 5 * delta]
    span = max([3 * delta] + [float(np.abs(d).max()) for d in near]) * 1.15
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(arms) + 1.5), dpi=200)
    for i, a in enumerate(arms):
        dd = diffs[a]
        if not len(dd):
            continue
        if abs(dd.mean()) > 5 * delta:
            edge = -span if dd.mean() < 0 else span
            ax.annotate("", xy=(edge, i), xytext=(edge * 0.72, i),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, linewidth=1.6))
            ax.text(edge * 0.70, i - 0.32, f"off scale, mean {dd.mean():+.3f}, all {len(dd)} sources worse"
                    if (dd < 0).all() else f"off scale, mean {dd.mean():+.3f}",
                    color=ORANGE, fontsize=8, ha="left" if edge < 0 else "right", va="center")
            continue
        ax.scatter(dd.values, np.full(len(dd), i), s=20, color=GREY, alpha=0.85, linewidths=0, zorder=2)
        if len(dd) > 1:
            lo, hi = bootstrap_ci(dd.values)
            ax.plot([lo, hi], [i, i], color=BLUE, linewidth=2, solid_capstyle="round", zorder=3)
        ax.scatter([dd.mean()], [i], s=56, color=BLUE, edgecolors="white", linewidths=1.5, zorder=4)
    for i, a in enumerate(arms):
        if a in ARM_GROUP and i > 0:
            ax.axhline(i - 0.5, color=GRID, linewidth=0.8, zorder=0)
    ax.axvspan(-delta, delta, color=GRID, alpha=0.5, zorder=0, linewidth=0)
    ax.axvline(0, color=INK2, linewidth=0.8, zorder=1)
    ax.set_xlim(-span, span)
    ax.set_yticks(range(len(arms)), arms, color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(f"A0 Brier minus arm Brier per development source (positive = arm better). Grey band ±δ = {delta}",
                  color=INK2, fontsize=9)
    ax.set_title("Development pool. MLP arms against keeping every vote (A0), mean and 95% pointwise interval",
                 loc="left", color=INK, fontsize=10)
    _style(ax)
    fig.tight_layout()
    path = os.path.join(out, "dev_paired_differences.png")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return [path]


def _selected(folder, name):
    """Diagnostics rows of the setting each W2 or W2a run selected on inner validation (selection.csv)."""
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return None
    x = pd.read_csv(path)
    sel = pd.read_csv(os.path.join(folder, "selection.csv"))
    sel = sel[sel.family == "mlp"][["arm", "run", "setting"]]
    return x.merge(sel, on=["arm", "run", "setting"])


def plot_weights(folders, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grp = [g for g in (_selected(f, "w2_weights_by_group.csv") for f in folders) if g is not None]
    cur = [c for c in (_selected(f, "w2_weight_curve.csv") for f in folders) if c is not None]
    if not grp:
        return []
    grp, cur = pd.concat(grp), pd.concat(cur)
    grp.to_csv(os.path.join(out, "dev_w2_weights_by_group.csv"), index=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=200)
    colors = {"W2": BLUE, "W2f": GREY, "W2a": ORANGE}
    tr = cur[cur.kind == "training_rows"]
    for armname, c in colors.items():
        t = tr[tr.arm == armname]
        if not len(t):
            continue
        t = t.assign(w=t.mean_weight * t.n).groupby(["loss_lo", "loss_hi"])[["w", "n"]].sum().reset_index()
        mid = np.where(np.isinf(t.loss_hi), t.loss_lo + 0.5, (t.loss_lo + t.loss_hi) / 2)
        a1.plot(mid, t.w / t.n, color=c, linewidth=2, marker="o", markersize=5, label=armname)
    a1.axhline(1, color=INK2, linewidth=0.8)
    a1.set_xlabel("Training vote loss (nats), binned", color=INK2, fontsize=9)
    a1.set_ylabel("Mean normalised weight", color=INK2, fontsize=9)
    a1.set_title("Learned weight by loss", loc="left", color=INK, fontsize=10.5)
    a1.legend(frameon=False, fontsize=9)
    names = {0: "cooler", 1: "no change", 2: "warmer"}
    g = grp.assign(w=grp.mean_weight * grp.n).groupby(["arm", "class", "strong_sensation"])[["w", "n"]].sum().reset_index()
    g["mw"] = g.w / g.n
    keys = [(c, s) for c in range(3) for s in (False, True)]
    x = np.arange(len(keys))
    shown = [a for a in colors if (g.arm == a).any()]
    width = 0.8 / max(1, len(shown))
    for k, armname in enumerate(shown):
        c = colors[armname]
        gg = g[g.arm == armname].set_index(["class", "strong_sensation"]).reindex(keys)
        if gg.mw.notna().any():  # deviation from the mean weight of one, so a lollipop from 1
            xs = x + (k - (len(shown) - 1) / 2) * width
            a2.vlines(xs, 1, gg.mw.values, color=c, linewidth=2)
            a2.scatter(xs, gg.mw.values, s=36, color=c, edgecolors="white", linewidths=1.2, zorder=3)
    a2.axhline(1, color=INK2, linewidth=0.8)
    a2.set_xticks(x, [f"{names[c]}\n{'strong' if s else 'other'}" for c, s in keys], fontsize=8, color=INK)
    a2.set_title("Learned weight by vote group", loc="left", color=INK, fontsize=10.5)
    for ax in (a1, a2):
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.suptitle("Development pool. What the weighting networks learned, selected settings (above 1 counts more)",
                 x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.tight_layout()
    path = os.path.join(out, "w2_weights.png")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return [path]


def md_table(df):
    def f(v):
        return f"{v:.4f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else ("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([head, rule] + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def write_report(pool, st, summ, con, n_proj, a, figs):
    lines = ["# Development pool results (not confirmatory)", "",
             describe(pool, st) + ".", "",
             f"Scores are means over each arm's runs, averaged with equal weight over the {summ.sources.max()} development "
             f"sources. Contrast intervals are pointwise bootstraps over development sources, with no test and no "
             f"multiplicity control. The projected half width is 1.96 times the per source SD seen here over the square "
             f"root of the confirmatory count ({n_proj['all']} sources, {n_proj['F']} F sources for H3, {n_proj['strong']} "
             f"sources with at least {a.min_strong} strong sensation votes for the H2 noninferiority part). A ratio to the "
             f"margin well below 1 means the confirmatory run can separate effects of that size (gate 5).", "",
             "## Arms", "", md_table(summ), "",
             "## Contrasts and gate 5", "", md_table(con) if len(con) else "No contrasts available.", ""]
    for f in figs:
        lines += [f"![{os.path.basename(f)}]({os.path.basename(f)})", ""]
    open(os.path.join(a.out, "dev_report.md"), "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
