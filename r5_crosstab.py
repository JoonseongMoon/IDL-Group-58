"""Descriptive table for R5 (doc 16 A10). Mapped sensation by thermal preference on the primary cohort,
the +3 row split by cooling type and by source, and the share of each preference class that R5 removes.
No model is trained and no outer test is opened. Usage: python r5_crosstab.py --data data --out r5_crosstab"""
import argparse
import os

import pandas as pd

from cleanstudy.config import CLASSES
from cleanstudy.data import load_primary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d, info = load_primary(a.data)
    pref = d.y.map(dict(enumerate(CLASSES)))

    full = pd.crosstab(d.cls, pref).reindex(columns=CLASSES, fill_value=0)
    full["total"] = full.sum(axis=1)
    for c in CLASSES:
        full[f"{c}_pct"] = (100 * full[c] / full["total"]).round(1)
    full.to_csv(os.path.join(a.out, "sensation_by_preference.csv"))

    p3 = d[d.cls == 3]
    cool = pd.crosstab(p3.cooling_type.fillna("not recorded"), pref[p3.index]).reindex(columns=CLASSES, fill_value=0)
    cool["total"] = cool.sum(axis=1)
    cool.to_csv(os.path.join(a.out, "plus3_by_cooling.csv"))

    by_src = pd.crosstab(p3.group_id, pref[p3.index]).reindex(columns=CLASSES, fill_value=0)
    by_src["plus3_total"] = by_src.sum(axis=1)
    by_src["source_rows"] = d.groupby("group_id").size().reindex(by_src.index)
    by_src["plus3_share_of_source_pct"] = (100 * by_src.plus3_total / by_src.source_rows).round(1)
    by_src = by_src.sort_values("plus3_total", ascending=False)
    by_src.to_csv(os.path.join(a.out, "plus3_by_source.csv"))

    removed = pd.DataFrame({"class": CLASSES,
                            "votes": [int((d.y == i).sum()) for i in range(3)],
                            "removed_by_R5": [int(((d.y == i) & (d.cls == 3)).sum()) for i in range(3)]})
    removed["removed_pct"] = (100 * removed.removed_by_R5 / removed.votes).round(2)
    removed.to_csv(os.path.join(a.out, "r5_removal_by_class.csv"), index=False)

    half = int((d.thermal_sensation == 2.5).sum())
    print(f"Primary cohort {info['rows']} votes. Mapped +3 votes {len(p3)}, recorded 2.5 votes kept as +2 {half}")
    print("\nMapped sensation by preference\n", full.to_string())
    print("\n+3 votes by cooling type\n", cool.to_string())
    print("\nShare of each preference class removed by R5\n", removed.to_string(index=False))
    print(f"\n+3 votes in {len(by_src)} sources. Top 8\n", by_src.head(8).to_string())


if __name__ == "__main__":
    main()
