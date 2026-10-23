"""Load DB II v2.1.0, check the file hashes and build the primary cohort (doc 16 section 4)."""
import hashlib
import os

import numpy as np
import pandas as pd

from .config import CLASSES, EXPECTED_PRIMARY, EXPECTED_SHA256, FIVE

FILES = ["db_measurements_v2.1.0.csv.gz", "db_metadata.csv"]
KEEP_COLS = ["record_id", "building_id", "timestamp", "season", "subject_id", "age", "gender", "ht", "wt",
             "ta", "tr", "tg", "rh", "vel", "met", "clo", "t_out", "thermal_sensation", "thermal_acceptability",
             "thermal_preference", "thermal_comfort", "publication", "contributor", "country", "climate",
             "building_type", "cooling_type", "building_id_inf"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def map_sensation(x):
    """Contract mapping. Nearest integer, exact halves toward neutral (2.5 -> 2, -0.5 -> 0)."""
    x = np.asarray(x, dtype=float)
    return np.clip(np.sign(x) * np.ceil(np.abs(x) - 0.5), -3, 3)


def load_primary(data_dir, verify_hash=True, strict_counts=True):
    paths = [os.path.join(data_dir, f) for f in FILES]
    hashes = {f: sha256(p) for f, p in zip(FILES, paths)}
    if verify_hash:
        for f in FILES:
            if hashes[f] != EXPECTED_SHA256[f]:
                raise ValueError(f"sha256 mismatch for {f}. Expected the pinned v2.1.0 file "
                                 f"{EXPECTED_SHA256[f]}, got {hashes[f]}. Run fetch_data.py again.")
    m = pd.read_csv(paths[0], low_memory=False)
    meta = pd.read_csv(paths[1])
    df = m.merge(meta, on="building_id", how="left", suffixes=("", "_meta"))
    s = (df.thermal_preference.notna() & df.thermal_sensation.between(-3, 3) & df.publication.notna()
         & (df.quality_assurance == "pass"))
    inval = ((df.rh < 0) | (df.rh > 100) | (df.vel < 0) | (df.clo < 0) | (df.met <= 0)).fillna(False)
    s &= ~inval
    d = df.loc[s, KEEP_COLS].copy().reset_index(drop=True)

    # sources ordered as in the stage 1 audit (rows, descending), so G01 is the largest group
    counts = d.publication.value_counts()
    order = sorted(counts.index, key=lambda p: (-counts[p], p))
    code = {p: i for i, p in enumerate(order)}
    d["src"] = d.publication.map(code).astype(np.int64)
    d["group_id"] = d.src.map(lambda i: f"G{i + 1:02d}")

    d["cls"] = map_sensation(d.thermal_sensation.values).astype(np.int64)
    d["y"] = d.thermal_preference.map({c: i for i, c in enumerate(CLASSES)}).astype(np.int64)
    d["strong"] = d.cls.abs() >= 2
    d["has_tav"] = d.thermal_acceptability.notna()

    # missingness group per source (F, P, S)
    grp = {}
    for sid, g in d.groupby("src"):
        miss = g[FIVE].isna().mean()
        if (miss == 1.0).any():
            grp[sid] = "S"
        elif g[FIVE].notna().all(axis=1).all():
            grp[sid] = "F"
        else:
            grp[sid] = "P"
    d["mgroup"] = d.src.map(grp)

    info = {"sha256": hashes, "rows": int(len(d)), "sources": int(d.src.nunique()),
            "mgroup_sources": {k: int(v) for k, v in pd.Series(grp).value_counts().items()}}
    if strict_counts:
        ok = (info["rows"] == EXPECTED_PRIMARY["rows"] and info["sources"] == EXPECTED_PRIMARY["sources"]
              and all(info["mgroup_sources"].get(k, 0) == EXPECTED_PRIMARY[k] for k in "FPS"))
        if not ok:
            raise ValueError(f"Primary cohort does not match the stage 1 audit. Got {info}, expected {EXPECTED_PRIMARY}")
    return d, info


def cooling_label(types):
    """Source cooling label (doc 16 A10), from the cooling types recorded on its rows.
    AC when every recorded row is air conditioned, NV when every recorded row is naturally ventilated,
    otherwise mixed. Mixed covers sources with two or more types, sources of mixed mode buildings only
    and sources with no recorded type. Non predictive, uses building metadata only."""
    k = set(pd.Series(types).dropna().unique())
    if k == {"air conditioned"}:
        return "AC"
    if k == {"naturally ventilated"}:
        return "NV"
    return "mixed"


def source_table(d):
    t = d.groupby("src").agg(group_id=("group_id", "first"), publication=("publication", "first"),
                             rows=("y", "size"), mgroup=("mgroup", "first"),
                             n_cooler=("y", lambda v: int((v == 0).sum())),
                             n_no_change=("y", lambda v: int((v == 1).sum())),
                             n_warmer=("y", lambda v: int((v == 2).sum()))).reset_index()
    t["cooling"] = t.src.map(d.groupby("src").cooling_type.agg(cooling_label))
    t["nv_rows"] = t.src.map((d.cooling_type == "naturally ventilated").groupby(d.src).sum()).astype(int)
    return t


def median_source(d):
    """The source of median size among all sources, used for the runtime benchmark (doc 16 A8)."""
    t = source_table(d).sort_values(["rows", "src"]).reset_index(drop=True)
    return int(t.loc[len(t) // 2, "src"])


DUP_COLS = ["timestamp", "age", "gender", "ht", "wt", "ta", "tr", "tg", "rh", "vel", "met", "clo", "t_out",
            "thermal_sensation", "thermal_acceptability", "thermal_preference", "thermal_comfort"]


def cross_source_duplicates(d, min_filled=8):
    """Rows identical on every recorded field across two different sources.
    Evidence for the provenance gate only. Rows with fewer than min_filled recorded fields are skipped,
    because sparse rows match by chance."""
    x = d[DUP_COLS].copy()
    filled = x.notna().sum(axis=1)
    x = x[filled >= min_filled].astype(str)
    key = pd.util.hash_pandas_object(x, index=False)
    tmp = pd.DataFrame({"key": key.values, "src": d.loc[x.index, "src"].values,
                        "group_id": d.loc[x.index, "group_id"].values})
    multi = tmp.groupby("key").src.nunique()
    keys = multi.index[multi > 1]
    sub = tmp[tmp.key.isin(keys)]
    if sub.empty:
        return pd.DataFrame(columns=["group_a", "group_b", "shared_records"])
    pairs = {}
    for k, g in sub.groupby("key"):
        gs = sorted(g.group_id.unique())
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                pairs[(gs[i], gs[j])] = pairs.get((gs[i], gs[j]), 0) + 1
    out = pd.DataFrame([{"group_a": a, "group_b": b, "shared_records": n} for (a, b), n in pairs.items()])
    return out.sort_values("shared_records", ascending=False).reset_index(drop=True)
