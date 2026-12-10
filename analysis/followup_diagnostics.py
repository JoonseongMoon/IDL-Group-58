"""Exploratory follow up diagnostics (docs/FOLLOWUP_DIAGNOSTICS.md). Trains no model.

1. Source influence: each confirmatory source left out of the summary in turn (not out of training).
2. MLP contrasts by missingness group F, P and S.
3. Learned weights of W2, W2f and W2a by vote group and by training loss, selected settings only.

Run from the repository root.
Usage: python analysis/followup_diagnostics.py --data data --freeze freeze.json --runs runs/final_v1 --scored runs/final_v1_scored --out runs/followup_diag"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cleanstudy.config import CLASSES  # noqa: E402
from cleanstudy.data import load_primary  # noqa: E402
from cleanstudy.stats import bootstrap_ci, family_h1, h2, h3  # noqa: E402

COLORS = {"W2": "#2a78d6", "W2f": "#1baf7a", "W2a": "#eb6834"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb"


def contrasts(sc, rules, enough_strong, f_sources):
    """Per source differences of the MLP contrasts, built as in score_sealed.py."""
    ens = sc[sc.family == "mlp"]

    def arm(name, rule="-", metric="brier"):
        s = ens[(ens.arm == name) & (ens.rule == rule)]
        return s.groupby("group_id")[metric].mean()

    def bal(metric):
        ch = sc[sc.arm == "BAL_four_group"][["group_id", "run", "rule"]].rename(columns={"rule": "arm"})
        m = ch.merge(ens[ens.rule == "-"], on=["group_id", "run", "arm"])
        return m.groupby("group_id")[metric].mean()
    a0 = arm("A0")
    out = {}
    for r in rules:
        out[f"H1a A0 - {r}"] = (a0 - arm("RULE", r)).dropna()
        out[f"H1b C2 - {r}"] = (arm("C2", r) - arm("RULE", r)).dropna()
    out["H2 BAL - W2 (Brier)"] = (bal("brier") - arm("W2")).dropna()
    dl = (bal("strong_logloss") - arm("W2", metric="strong_logloss")).dropna()
    out["H2 BAL - W2 (strong sensation log loss)"] = dl[dl.index.isin(enough_strong)]
    d3 = (arm("RULE", "R0") - a0).dropna()
    out["H3 R0 - A0 (F sources)"] = d3[d3.index.isin(f_sources)]
    return out


def decisions(con, rules, an):
    """The frozen decision rule applied to a set of per source differences."""
    dec = {}
    for fam in ("H1a", "H1b"):
        names = [n for n in con if n.startswith(fam)]
        res = family_h1({n: con[n].values for n in names}, n_perm=an["n_perm"], delta=an["delta"])
        dec.update({r["rule"]: r["decision"] for r in res})
    r2 = h2(con["H2 BAL - W2 (Brier)"].values, con["H2 BAL - W2 (strong sensation log loss)"].values, an["m_L"], n_perm=an["n_perm"])
    dec["H2 BAL - W2 (Brier)"] = "superior" if (r2["brier_p"] < 0.05 and r2["brier_mean"] > 0) else "superiority not shown"
    dec["H2 BAL - W2 (strong sensation log loss)"] = "noninferior" if r2["strong_ll_ni_p"] < 0.05 else "noninferiority not shown"
    r3 = h3(con["H3 R0 - A0 (F sources)"].values, an["m_B"], n_perm=an["n_perm"])
    dec["H3 R0 - A0 (F sources)"] = ("noninferior" if r3["noninferior"] else "noninferiority not shown") + (", superior" if r3.get("superior") else "")
    return dec


def weights(runs, sources):
    grp, cur = [], []
    for g in sources:
        f = os.path.join(runs, g)
        sel = pd.read_csv(os.path.join(f, "selection.csv"))
        sel = sel[sel.family == "mlp"][["arm", "run", "setting"]]
        wg = pd.read_csv(os.path.join(f, "w2_weights_by_group.csv")).merge(sel, on=["arm", "run", "setting"])
        wc = pd.read_csv(os.path.join(f, "w2_weight_curve.csv")).merge(sel, on=["arm", "run", "setting"])
        wc = wc[wc.kind == "training_rows"]
        a = wg.assign(w=wg.mean_weight * wg.n).groupby(["arm", "class", "strong_sensation"])[["w", "n"]].sum().reset_index()
        a["mean_weight"], a["group_id"] = a.w / a.n, g
        b = wc.assign(w=wc.mean_weight * wc.n).groupby(["arm", "loss_lo", "loss_hi"])[["w", "n"]].sum().reset_index()
        b["mean_weight"], b["group_id"] = b.w / b.n, g
        grp.append(a)
        cur.append(b)
    q = lambda s: pd.Series({"splits": s.count(), "mean_weight": s.mean(), "p05": s.quantile(0.05), "p95": s.quantile(0.95)})
    grp, cur = pd.concat(grp), pd.concat(cur)
    gs = grp.groupby(["arm", "class", "strong_sensation"]).mean_weight.apply(q).unstack().reset_index()
    gs["class"] = gs["class"].map(dict(enumerate(CLASSES)))
    share = grp.groupby(["arm", "class", "strong_sensation"]).n.sum() / grp.groupby("arm").n.sum()
    gs["share_of_sampled_votes"] = share.values
    cs = cur.groupby(["arm", "loss_lo", "loss_hi"]).mean_weight.apply(q).unstack().reset_index()
    cshare = cur.groupby(["arm", "loss_lo", "loss_hi"]).n.sum() / cur.groupby("arm").n.sum()
    cs["share_of_sampled_votes"] = cshare.values
    return gs, cs


def plot_weights(gs, cs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200, facecolor=SURFACE)
    for arm, c in COLORS.items():
        t = cs[cs.arm == arm]
        mid = np.where(np.isinf(t.loss_hi), t.loss_lo + 0.5, (t.loss_lo + t.loss_hi) / 2)
        a1.fill_between(mid, t.p05, t.p95, color=c, alpha=0.13, linewidth=0)
        a1.plot(mid, t.mean_weight, color=c, linewidth=2, marker="o", markersize=5, label=arm)
    keys = [(c, s) for c in CLASSES for s in (False, True)]
    x = np.arange(len(keys))
    for k, (arm, c) in enumerate(COLORS.items()):
        t = gs[gs.arm == arm].set_index(["class", "strong_sensation"]).reindex(keys)
        xs = x + (k - 1) * 0.24
        a2.vlines(xs, t.p05, t.p95, color=c, linewidth=5, alpha=0.2)
        a2.scatter(xs, t.mean_weight, s=42, color=c, edgecolors=SURFACE, linewidths=1.4, zorder=3, label=arm)
    a2.set_xticks(x, [f"{c}\n{'strong' if s else 'other'}" for c, s in keys], fontsize=8.5, color=INK)
    a1.set_xlabel("Training vote loss (nats), binned. The last point is loss above 4", color=INK2, fontsize=9)
    a1.set_title("Mean learned weight by training loss", loc="left", color=INK, fontsize=10.5)
    a2.set_title("Mean learned weight by vote group", loc="left", color=INK, fontsize=10.5)
    for ax in (a1, a2):
        ax.axhline(1, color=INK2, linewidth=0.9)
        ax.set_ylabel("Normalised weight (1 = average vote)", color=INK2, fontsize=9)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8.5, length=0)
        ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle("Exploratory. What the weighting networks learned, selected settings, mean over 37 outer splits (bands: 5th to 95th percentile of splits)",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = os.path.join(out, "learned_weights.png")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--freeze", default="freeze.json")
    ap.add_argument("--runs", default=os.path.join("runs", "final_v1"))
    ap.add_argument("--scored", default=os.path.join("runs", "final_v1_scored"))
    ap.add_argument("--out", default=os.path.join("runs", "followup_diag"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fz = json.load(open(a.freeze))
    an, rules, conf = fz["analysis"], fz["config"]["course_rules"], fz["confirmatory_sources"]
    d, _ = load_primary(a.data)
    mg = d.groupby("group_id").mgroup.first()
    n_strong = d.groupby("group_id").strong.sum()
    enough = set(n_strong[n_strong >= an["min_strong"]].index)
    fsrc = set(mg[mg == "F"].index) & set(conf)
    sc = pd.read_csv(os.path.join(a.scored, "per_source_runs.csv"))
    sc.loc[sc.family == "choice", "family"] = "mlp_choice"
    con = contrasts(sc, rules, enough, fsrc)
    stored = json.load(open(os.path.join(a.scored, "hypotheses.json")))["mlp"]
    for r in stored["H1a"]:  # the rebuilt contrasts must reproduce the confirmatory means
        assert abs(con[f"H1a A0 - {r['rule']}"].mean() - r["mean"]) < 1e-12, r["rule"]
    assert abs(con["H2 BAL - W2 (Brier)"].mean() - stored["H2"]["brier_mean"]) < 1e-12
    assert abs(con["H2 BAL - W2 (strong sensation log loss)"].mean() - stored["H2"]["strong_ll_mean"]) < 1e-12
    assert abs(con["H3 R0 - A0 (F sources)"].mean() - stored["H3"]["mean"]) < 1e-12

    full = decisions(con, rules, an)
    loo = {}
    for g in conf:
        loo[g] = ({n: v.drop(index=g, errors="ignore") for n, v in con.items()})
    loo_dec = {g: decisions(c, rules, an) for g, c in loo.items()}
    inf = []
    for n, v in con.items():
        means = pd.Series({g: loo[g][n].mean() for g in v.index})
        far = (means - v.mean()).abs().idxmax()
        changed = sorted(g for g in v.index if loo_dec[g][n] != full[n])
        inf.append({"contrast": n, "sources": len(v), "mean": v.mean(), "loo_mean_min": means.min(), "loo_mean_max": means.max(),
                    "most_influential_source": far, "its_difference": v[far], "mean_without_it": means[far],
                    "decision": full[n], "leave_one_out_sets_with_another_decision": len(changed),
                    "which": "; ".join(f"{g}: {loo_dec[g][n]}" for g in changed)})
    inf = pd.DataFrame(inf)
    inf.to_csv(os.path.join(a.out, "influence.csv"), index=False)

    grp = []
    for n, v in con.items():
        if n.startswith("H3"):
            continue
        for m in ("F", "P", "S"):
            x = v[mg.reindex(v.index) == m]
            if not len(x):
                continue
            lo, hi = bootstrap_ci(x.values) if len(x) > 1 else (np.nan, np.nan)
            margin = an["m_L"] if "log loss" in n else an["delta"]
            grp.append({"contrast": n, "group": m, "sources": len(x), "mean": x.mean(), "ci_low": lo, "ci_high": hi,
                        "min": x.min(), "max": x.max(), "sources_beyond_margin_negative": int((x < -margin).sum()),
                        "sources_beyond_margin_positive": int((x > margin).sum())})
    grp = pd.DataFrame(grp)
    grp.to_csv(os.path.join(a.out, "by_missingness_group.csv"), index=False)

    gs, cs = weights(a.runs, conf)
    gs.to_csv(os.path.join(a.out, "weights_by_group.csv"), index=False)
    cs.to_csv(os.path.join(a.out, "weights_by_loss.csv"), index=False)
    fig = plot_weights(gs, cs, a.out)
    pd.set_option("display.width", 260, "display.max_colwidth", 80)
    with open(os.path.join(a.out, "followup_report.md"), "w") as f:
        f.write("# Exploratory follow up diagnostics\n\nDescriptive. Method in docs/FOLLOWUP_DIAGNOSTICS.md. MLP, confirmatory sources. "
                "Positive differences favour the second arm of a contrast.\n\n## Source influence (left out of the summary, not of training)\n\n```\n"
                + inf.round(5).to_string(index=False) + "\n```\n\n## By missingness group\n\n```\n" + grp.round(5).to_string(index=False)
                + "\n```\n\n## Learned weights by vote group\n\n```\n" + gs.round(4).to_string(index=False)
                + "\n```\n\n## Learned weights by training loss\n\n```\n" + cs.round(4).to_string(index=False)
                + f"\n```\n\n![{os.path.basename(fig)}]({os.path.basename(fig)})\n")
    print(inf.round(4).to_string(index=False))
    print(grp.round(4).to_string(index=False))
    print(gs.round(3).to_string(index=False))
    print(cs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
