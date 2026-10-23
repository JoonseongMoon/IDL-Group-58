"""Outer and inner source splits with role checks (doc 16 section 5 and A10).

Inner fold k (0 based) validates on group k, weights on group k+1 and trains on the other three.
Fold 1 in the protocol is k = 0 here."""
import numpy as np

K = 5
MGROUPS = ["F", "P", "S"]
COOLING = ["NV", "mixed", "AC"]


def inner_groups(src_table, outer_src, seed, scheme="v2"):
    """Seeded draw of the 44 development sources into five groups.

    v2 (doc 16 A10, default). Strata are F, P, S crossed with the source cooling label (NV, mixed, AC),
    dealt from the stratum with the most sources in the full 45 source table to the one with the fewest
    (ties in the fixed order F, P, S and NV, mixed, AC), so the order is the same in every outer split.
    Inside a stratum sources are sorted by size, largest first, and every full block of five goes one to
    each group in a seeded random order. Each source of a partial block goes to the group with the fewest
    sources, then the fewest sources of its F, P, S group, then the fewest sources of its cooling label,
    then the fewest votes, then a seeded random draw. Every group ends with 8 or 9 sources. The balance of
    F, P, S and cooling labels is checked over all 45 outer splits by audit_splits.py, not guaranteed by
    construction.

    v1 is the 18 October scheme (F, P, S and size only), kept to reproduce the smoke run in DEV_LOG."""
    rng = np.random.default_rng([seed, int(outer_src), 7])
    dev = src_table[src_table.src != outer_src]
    groups = [[] for _ in range(K)]
    if scheme == "v1":
        for mg in MGROUPS:
            s = dev[dev.mgroup == mg].sort_values(["rows", "src"], ascending=[False, True]).src.tolist()
            for i in range(0, len(s), K):
                block = s[i:i + K]
                if len(block) == K:
                    order = rng.permutation(K)
                else:
                    counts = np.array([len(g) for g in groups], dtype=float)
                    order = np.lexsort((rng.random(K), counts))[:len(block)]
                for member, g in zip(block, order):
                    groups[int(g)].append(int(member))
        return [sorted(g) for g in groups]
    if scheme != "v2":
        raise ValueError(f"unknown inner group scheme {scheme}")

    rows = dict(zip(dev.src, dev.rows))
    cnt = {k: np.zeros(K) for k in ["n", "rows"] + MGROUPS + COOLING}

    def put(member, g, mg, cl):
        groups[g].append(int(member))
        for key, add in (("n", 1), ("rows", rows[member]), (mg, 1), (cl, 1)):
            cnt[key][g] += add

    strata = [(mg, cl) for mg in MGROUPS for cl in COOLING]
    # stratum order is fixed by the full source table, so it does not change with the outer source
    size = {s: int(((src_table.mgroup == s[0]) & (src_table.cooling == s[1])).sum()) for s in strata}
    strata = sorted(strata, key=lambda s: (-size[s], strata.index(s)))
    for mg, cl in strata:
        s = dev[(dev.mgroup == mg) & (dev.cooling == cl)].sort_values(["rows", "src"], ascending=[False, True]).src.tolist()
        for i in range(0, len(s), K):
            block = s[i:i + K]
            if len(block) == K:
                for member, g in zip(block, rng.permutation(K)):
                    put(member, int(g), mg, cl)
            else:
                for member in block:
                    # np.lexsort sorts by the last key first
                    g = int(np.lexsort((rng.random(K), cnt["rows"], cnt[cl], cnt[mg], cnt["n"]))[0])
                    put(member, g, mg, cl)
    return [sorted(g) for g in groups]


def group_balance(groups, src_table):
    """Composition of each inner group, for split_roles.json and the balance audit."""
    t = src_table.set_index("src")
    out = []
    for g in groups:
        sub = t.loc[g]
        out.append({"sources": len(g), "rows": int(sub.rows.sum()),
                    **{f"n_{m}": int((sub.mgroup == m).sum()) for m in MGROUPS},
                    **{f"n_{c}": int((sub.cooling == c).sum()) for c in COOLING},
                    "nv_vote_share": round(float(sub.nv_rows.sum() / max(1, sub.rows.sum())), 3)})
    return out


def fold_roles(groups, k):
    val = groups[k]
    weight = groups[(k + 1) % K]
    train = [s for j in range(K) if j not in (k, (k + 1) % K) for s in groups[j]]
    return {"train": sorted(train), "weight": sorted(weight), "val": sorted(val)}


def verify_split(groups, roles_by_fold, outer_src, all_sources):
    """Raise AssertionError on any overlap. Returns a list of the checks that passed."""
    checks = []
    flat = [s for g in groups for s in g]
    assert len(flat) == len(set(flat)), "a source sits in two inner groups"
    assert outer_src not in flat, "outer test source inside the development groups"
    assert set(flat) | {outer_src} == set(all_sources), "development groups plus outer source do not cover every source"
    checks.append(f"5 inner groups are disjoint, hold {len(flat)} development sources, exclude outer source {outer_src}")
    for k, r in roles_by_fold.items():
        a, b, c = set(r["train"]), set(r["weight"]), set(r["val"])
        assert not (a & b or a & c or b & c), f"fold {k}: a source plays two roles"
        assert a | b | c == set(flat), f"fold {k}: roles do not cover the development sources"
        assert outer_src not in a | b | c, f"fold {k}: outer source has an inner role"
        checks.append(f"fold {k + 1}: train {len(a)}, weight {len(b)}, val {len(c)} sources, disjoint, outer excluded")
    return checks


def verify_spec_rows(spec, src_arr, roles, outer_src, mode):
    """Row level check for one model. Ordinary arms may train on train and weight sources. W2 and the
    three group balancing arms (B1t, B2t) only on train sources, W2 meta rows only on weight sources,
    validation only on val sources. No test rows anywhere."""
    tr = set(np.unique(src_arr[spec["train_idx"]]).tolist())
    va = set(np.unique(src_arr[spec["val_idx"]]).tolist())
    allowed = set(roles["train"]) if mode in ("mwnet", "train_only") else set(roles["train"]) | set(roles["weight"])
    assert tr <= allowed, f"{spec['tag']}: training rows from a source outside its role"
    assert va <= set(roles["val"]), f"{spec['tag']}: validation rows outside the validation group"
    assert outer_src not in tr | va, f"{spec['tag']}: outer test rows used"
    if mode == "mwnet":
        me = set(np.unique(src_arr[spec["meta_idx"]]).tolist())
        assert me <= set(roles["weight"]), f"{spec['tag']}: meta rows outside the weighting group"
        assert outer_src not in me
