"""Print every primary source with its group id, so the development pool can be written as group ids.
Non predictive. Usage: python list_sources.py --data data [--out sources.csv]"""
import argparse

import pandas as pd

from cleanstudy.data import load_primary, source_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="sources.csv")
    a = ap.parse_args()
    d, _ = load_primary(a.data)
    st = source_table(d)
    st["contributor"] = st.src.map(d.groupby("src").contributor.agg(lambda s: "|".join(sorted(s.dropna().unique()))))
    st["strong_votes"] = st.src.map(d.groupby("src").strong.sum()).astype(int)
    cols = ["group_id", "rows", "mgroup", "cooling", "strong_votes", "contributor", "publication"]
    st[cols].to_csv(a.out, index=False)
    with pd.option_context("display.max_colwidth", 70, "display.width", 200, "display.max_rows", 100):
        print(st[cols].to_string(index=False))
    print(f"\nWritten to {a.out}")


if __name__ == "__main__":
    main()
