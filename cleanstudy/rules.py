"""Cleaning rules under the implementation contract (doc 16 section 6 and A4, A5, A10).

Every function takes the rows an arm trains on, before deletion, and returns
keep (bool array over those rows) and pool (rows that matched controls may draw from).
Thresholds are fitted on those rows only. A missing value never triggers removal in R3, R6 and R7."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from .config import FIVE

R3_LIMITS = {"ta": (15, 35), "rh": (10, 89), "vel": (0, 0.45), "clo": (0.08, 1.2), "met": (0.8, 3)}
R6_VARS = ["vel", "met", "clo", "t_out", "tg"]
LABEL_BASED = {"R1", "R2", "R4", "R5", "R7", "N2", "N2s"}
AFTER_R0 = {"R4", "N2", "N2s"}


def complete_case(d):
    return d[FIVE].notna().all(axis=1).values


def _sd_outlier(x, k=3.0):
    x = pd.Series(x, dtype=float)
    rec = x.notna()
    if rec.sum() < 2:
        return np.zeros(len(x), dtype=bool), (np.nan, np.nan)
    mu, sd = x[rec].mean(), x[rec].std()
    if not np.isfinite(sd) or sd == 0:
        return np.zeros(len(x), dtype=bool), (mu, sd)
    return (rec & ((x - mu).abs() > k * sd)).values, (float(mu), float(sd))


def match_clusters(cont):
    """Cluster to class assignment for N2 (doc 16 A10).

    cont[i, j] counts rows in cluster i whose label is class j (square, k = number of classes).
    Among assignments in which every assigned cluster and class cell is nonzero, the one that keeps the
    most rows is chosen, which is the selection rule the two reviewers report from Tan et al. 2025.
    Zero cells get a penalty larger than the total count, so any assignment with a zero cell costs more
    than every assignment without one. If no assignment without a zero cell exists, the result keeps the
    fewest zero cells and then the most rows, and nonzero_ok is False (the contract failure rule then
    applies, since a class with a zero cell keeps no vote)."""
    cont = np.asarray(cont, dtype=np.int64)
    penalty = float(cont.sum() + 1)
    cost = np.where(cont > 0, -cont.astype(float), penalty)
    r, c = linear_sum_assignment(cost)
    nonzero_ok = bool((cont[r, c] > 0).all())
    return r, c, nonzero_ok


def _cluster_match(z, labels, k, seed):
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(z)
    cl = km.labels_
    classes = np.unique(labels)
    cont = np.zeros((k, len(classes)), dtype=np.int64)
    for i in range(k):
        for j, c in enumerate(classes):
            cont[i, j] = np.sum((cl == i) & (labels == c))
    r, c, nonzero_ok = match_clusters(cont)
    mapping = {int(i): classes[j] for i, j in zip(r, c)}
    matched = np.array([mapping.get(int(i), None) for i in cl], dtype=object)
    info = {"cluster_to_class": {str(a): int(b) for a, b in mapping.items()},
            "nonzero_assignment": nonzero_ok,
            "kept_per_class": {str(int(classes[j])): int(cont[i, j]) for i, j in zip(r, c)}}
    return np.array([m is not None and m == l for m, l in zip(matched, labels)]), info


def apply_rule(name, d, seed=0):
    n = len(d)
    allrows = np.ones(n, dtype=bool)
    info = {}
    if name == "R0":
        return complete_case(d), allrows, info
    if name == "R1":
        drop = ((d.cls >= 1) & (d.y == 2)) | ((d.cls <= -1) & (d.y == 0))
        return ~drop.values, allrows, info
    if name == "R2":
        drop = d.has_tav & (d.y == 1) & (d.thermal_acceptability == "unacceptable")
        return ~drop.values, allrows, info
    if name == "R3":
        drop = np.zeros(n, dtype=bool)
        for v, (a, z) in R3_LIMITS.items():
            drop |= (d[v].notna() & ~d[v].between(a, z)).values
        return ~drop, allrows, info
    if name == "R5":
        return (d.cls != 3).values, allrows, info
    if name == "R6":
        drop = np.zeros(n, dtype=bool)
        for v in R6_VARS:
            o, (mu, sd) = _sd_outlier(d[v].values)
            drop |= o
            info[v] = {"mean": mu, "sd": sd}
        return ~drop, allrows, info
    if name == "R7":
        drop = np.zeros(n, dtype=bool)
        cls = d.cls.values
        for c in np.unique(cls):
            idx = np.where(cls == c)[0]
            o, (mu, sd) = _sd_outlier(d.ta.values[idx])
            drop[idx[o]] = True
            info[int(c)] = {"mean": mu, "sd": sd}
        return ~drop, allrows, info
    if name in AFTER_R0:
        cc = complete_case(d)
        sub = d.loc[cc, FIVE].astype(float)
        mu, sd = sub.mean(), sub.std().replace(0, 1.0)
        z = ((sub - mu) / sd).values
        keep = np.zeros(n, dtype=bool)
        idx = np.where(cc)[0]
        if name == "R4":
            cls = d.cls.values[cc]
            ok = np.ones(len(idx), dtype=bool)
            for c in np.unique(cls):
                j = np.where(cls == c)[0]
                dist = np.sqrt(((z[j] - z[j].mean(axis=0)) ** 2).sum(axis=1))
                q1, q3 = np.quantile(dist, [0.25, 0.75])
                ok[j] = dist <= q3 + 1.5 * (q3 - q1)
            keep[idx] = ok
        elif name == "N2":
            labels = d.y.values[cc]
            ok, info = _cluster_match(z, labels, k=len(np.unique(labels)), seed=seed)
            keep[idx] = ok
        elif name == "N2s":
            labels = d.cls.values[cc]
            ok, info = _cluster_match(z, labels, k=len(np.unique(labels)), seed=seed)
            keep[idx] = ok
        return keep, cc, info
    raise ValueError(f"unknown rule {name}")


def class_counts(y, n_classes=3):
    return np.bincount(np.asarray(y, dtype=np.int64), minlength=n_classes)


def failed_classes(y_before, y_after, n_classes=3):
    """Contract failure. A class present before the rule has no vote left after it."""
    before = class_counts(y_before, n_classes)
    after = class_counts(y_after, n_classes)
    return [c for c in range(n_classes) if before[c] > 0 and after[c] == 0]


def c1_keep(pool, n_keep, rng):
    """C1. Random deletion inside the pool to the rule's retained count."""
    idx = np.where(pool)[0]
    keep = np.zeros(len(pool), dtype=bool)
    keep[rng.choice(idx, size=int(n_keep), replace=False)] = True
    return keep


def c2_keep(pool, rule_keep, src, y, rng):
    """C2. Random deletion matching the rule's retained count in every source by preference class cell."""
    keep = np.zeros(len(pool), dtype=bool)
    cells = pd.DataFrame({"s": src, "y": y, "pool": pool, "rk": rule_keep})
    for (s, c), g in cells[cells.pool].groupby(["s", "y"]):
        k = int(g.rk.sum())
        if k:
            keep[rng.choice(g.index.values, size=k, replace=False)] = True
    return keep
