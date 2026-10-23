"""Development pool (doc 16 sections 5 and A11).

The pool is the set of sources whose outer test scores may be opened before the code freeze. It is read from
a JSON file, by default dev_pool.json next to the scripts:

  {"sources": ["G01", "Oseland ...", ...],      group ids or publication strings, the eight seed 2026 sources
   "merged_into_dev": [],                        sources moved to development by the provenance merge rule
   "note": "..."}

A source given by publication string matches when the string equals the publication exactly, or when it is
a case insensitive substring of exactly one publication. Anything ambiguous or unmatched stops the run.

Rules this module enforces
  Development sources stay in every confirmatory split as training, weighting or validation sources. They only
  leave the set of outer test sources.
  The midterm scorer opens only development sources. The confirmatory runner and scorer skip them.
  Provenance merge rule. A group merged with a development source is development as a whole, so its other
  part goes into merged_into_dev before any confirmatory test is opened."""
import hashlib
import json
import os

DEFAULT_PATH = "dev_pool.json"


def _resolve(entry, st):
    e = str(entry).strip()
    by_gid = st[st.group_id == e]
    if len(by_gid) == 1:
        return int(by_gid.src.iloc[0])
    exact = st[st.publication == e]
    if len(exact) == 1:
        return int(exact.src.iloc[0])
    sub = st[st.publication.str.lower().str.contains(e.lower(), regex=False)]
    if len(sub) == 1:
        return int(sub.src.iloc[0])
    if len(sub) > 1:
        raise ValueError(f"dev pool entry {e!r} matches {len(sub)} sources: {', '.join(sub.group_id)}. Use group ids")
    raise ValueError(f"dev pool entry {e!r} matches no source. Run list_sources.py and use its group ids")


def load_dev_pool(path, st, required=True):
    """Returns a dict with src (sorted list of ints), group_ids, the raw file and its sha256.
    With required False, a missing file returns None."""
    if not path or not os.path.exists(path):
        if required:
            raise SystemExit(f"No development pool file at {path}. Copy dev_pool.json, fill in the eight sources "
                             f"(list_sources.py prints every group id), then run again.")
        return None
    raw = open(path, "rb").read()
    cfg = json.loads(raw)
    entries = list(cfg.get("sources", [])) + list(cfg.get("merged_into_dev", []))
    if not entries:
        if required:
            raise SystemExit(f"{path} lists no sources yet. Fill in the eight seed 2026 sources first.")
        return None
    src = sorted({_resolve(e, st) for e in entries})
    gid = dict(zip(st.src, st.group_id))
    return {"src": src, "group_ids": [gid[s] for s in src], "n_drawn": len(cfg.get("sources", [])),
            "n_merged": len(cfg.get("merged_into_dev", [])), "note": cfg.get("note", ""),
            "sha256": hashlib.sha256(raw).hexdigest(), "path": os.path.abspath(path)}


def describe(pool, st):
    t = st.set_index("src").loc[pool["src"]]
    mix = t.mgroup.value_counts().to_dict()
    return (f"{len(pool['src'])} development sources ({pool['n_drawn']} drawn, {pool['n_merged']} merged in): "
            f"{', '.join(pool['group_ids'])}. F {mix.get('F', 0)}, P {mix.get('P', 0)}, S {mix.get('S', 0)}. "
            f"{len(st) - len(pool['src'])} confirmatory sources")
