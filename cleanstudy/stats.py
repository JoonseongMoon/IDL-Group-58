"""Inference helpers for doc 16 section 14 (A1). Sources are the units.

sign_flip_test    paired sign-flip permutation test of the mean of per source differences
weighted_test     the same test for a weighted mean (vote weighted sensitivities)
equivalence_test  two one sided sign-flip tests shifted by +delta and -delta (doc 16 A11)
holm              Holm step down adjusted p values
bootstrap_ci      pointwise percentile interval of the mean, resampling sources
decide            the decision categories used by H1a, H1b, H2 and H3
"""
import numpy as np


def sign_flip_test(d, shift=0.0, alternative="two-sided", n_perm=100_000, seed=0, exact_max_n=16):
    """d are per source differences (positive favours the second arm). shift adds a noninferiority margin,
    so H0 is mean(d) <= -shift when alternative is 'greater'. Exact enumeration when n <= exact_max_n."""
    x = np.asarray(d, dtype=float) + shift
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    obs = x.mean()
    if n <= exact_max_n:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        null = (signs * x).mean(axis=1)
        if alternative == "two-sided":
            return float(np.mean(np.abs(null) >= abs(obs) - 1e-15)), float(obs - shift)
        return float(np.mean(null >= obs - 1e-15)), float(obs - shift)
    rng = np.random.default_rng(seed)
    count = 0
    done = 0
    chunk = 10_000
    while done < n_perm:
        b = min(chunk, n_perm - done)
        s = rng.integers(0, 2, size=(b, n), dtype=np.int8) * 2 - 1
        null = (s * x).mean(axis=1)
        if alternative == "two-sided":
            count += int(np.sum(np.abs(null) >= abs(obs) - 1e-15))
        else:
            count += int(np.sum(null >= obs - 1e-15))
        done += b
    return float((1 + count) / (1 + n_perm)), float(obs - shift)


def weighted_test(d, w, shift=0.0, alternative="two-sided", n_perm=100_000, seed=0):
    """Sign-flip test of the weighted mean sum(w d) / sum(w). Each source keeps its weight, its sign flips."""
    d = np.asarray(d, dtype=float)
    w = np.asarray(w, dtype=float)
    ok = np.isfinite(d) & np.isfinite(w) & (w > 0)
    d, w = d[ok], w[ok]
    if not len(d):
        return float("nan"), float("nan")
    x = (d + shift) * w * len(w) / w.sum()
    p, m = sign_flip_test(x, alternative=alternative, n_perm=n_perm, seed=seed)
    return p, float(m - shift)


def equivalence_test(d, delta, n_perm=100_000, seed=0):
    """Two one sided tests with the sign-flip machinery (doc 16 A11). H0 is |mean| >= delta.
    The lower test rejects mean <= -delta, the upper test rejects mean >= delta. Returns the larger p,
    which is the equivalence p, and the mean. Rejection at 0.05 matches a 90% interval inside +-delta."""
    d = np.asarray(d, dtype=float)
    p_lo, mean = sign_flip_test(d, shift=delta, alternative="greater", n_perm=n_perm, seed=seed)
    p_hi, _ = sign_flip_test(-d, shift=delta, alternative="greater", n_perm=n_perm, seed=seed + 7919)
    return float(max(p_lo, p_hi)), mean


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def bootstrap_ci(d, n_boot=10_000, level=0.95, seed=0):
    x = np.asarray(d, dtype=float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def decide_superiority(mean, p_adj, alpha=0.05):
    if p_adj < alpha:
        return "benefit" if mean > 0 else "harm"
    return "inconclusive"


def family_h1(diffs_by_rule, alpha=0.05, n_perm=100_000, seed=0, delta=None):
    """H1a or H1b family. diffs_by_rule maps rule -> per source differences. Two sided, Holm.
    With delta, each rule also gets the equivalence test, Holm adjusted across the rules separately
    from the superiority p values (doc 16 A11). Decisions are benefit or harm (with ", below delta" when
    the mean is inside +-delta), else no meaningful difference when the equivalence test rejects,
    else inconclusive."""
    rules = list(diffs_by_rule)
    res = {r: sign_flip_test(diffs_by_rule[r], n_perm=n_perm, seed=seed + i) for i, r in enumerate(rules)}
    adj = holm([res[r][0] for r in rules]) if rules else []
    eq_adj = [float("nan")] * len(rules)
    eq_p = {}
    if delta is not None and rules:
        eq_p = {r: equivalence_test(diffs_by_rule[r], delta, n_perm=n_perm, seed=seed + 101 + i)[0]
                for i, r in enumerate(rules)}
        eq_adj = holm([eq_p[r] for r in rules])
    out = []
    for i, (r, pa) in enumerate(zip(rules, adj)):
        p, mean = res[r]
        x = np.asarray(diffs_by_rule[r], dtype=float)
        lo, hi = bootstrap_ci(x, seed=seed) if np.isfinite(x).any() else (float("nan"), float("nan"))
        dec = decide_superiority(mean, pa, alpha)
        equivalent = bool(delta is not None and eq_adj[i] < alpha)
        if delta is not None and dec != "inconclusive" and abs(mean) < delta:
            dec += ", below delta"
        if dec == "inconclusive" and equivalent:
            dec = "no meaningful difference"
        out.append({"rule": r, "n_sources": int(np.isfinite(x).sum()), "mean": mean, "p": p, "p_holm": float(pa),
                    "p_equivalence": float(eq_p.get(r, float("nan"))), "p_equivalence_holm": float(eq_adj[i]),
                    "equivalent_within_delta": equivalent, "ci_pointwise": (lo, hi), "decision": dec})
    return out


def h2(d_brier, d_strong_logloss, m_L, alpha=0.05, n_perm=100_000, seed=0):
    p1, mean1 = sign_flip_test(d_brier, n_perm=n_perm, seed=seed)
    p2, mean2 = sign_flip_test(d_strong_logloss, shift=m_L, alternative="greater", n_perm=n_perm, seed=seed + 1)
    supported = (p1 < alpha and mean1 > 0) and (p2 < alpha)
    return {"brier_mean": mean1, "brier_p": p1, "strong_ll_mean": mean2, "strong_ll_ni_p": p2, "supported": supported}


def h3(d, m_B, alpha=0.05, n_perm=100_000, seed=0):
    p_ni, mean = sign_flip_test(d, shift=m_B, alternative="greater", n_perm=n_perm, seed=seed)
    res = {"mean": mean, "ni_p": p_ni, "noninferior": p_ni < alpha}
    if res["noninferior"]:
        p_sup, _ = sign_flip_test(d, alternative="greater", n_perm=n_perm, seed=seed + 1)
        res.update({"sup_p": p_sup, "superior": p_sup < alpha})
    return res
