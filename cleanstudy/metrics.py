"""Scores. Multiclass Brier score is the sum over the three classes of squared error per vote, so it lies
between 0 and 2. The primary summary averages per source means with equal weight per source (doc 16 section 8).

Log loss clips the true class probability at EPS = 1e-7 after renormalising, which caps one vote's
contribution at -log(1e-7), about 16.12 nats (doc 16 A10). clipped_rows reports how often the clip binds,
so a finite mean log loss is never read as adequate class support.

Secondary scores (doc 16 section 8). Accuracy and macro F1 use the argmax class. ECE is the top label
expected calibration error with 15 equal width bins on the confidence of the argmax class."""
import numpy as np

EPS = 1e-7
LOGLOSS_CAP = float(-np.log(EPS))
ECE_BINS = 15


def brier_rows(p, y):
    p = np.asarray(p, dtype=np.float64)
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    return ((p - oh) ** 2).sum(axis=1)


def _true_prob(p, y):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return p[np.arange(len(y)), y]


def logloss_rows(p, y):
    return -np.log(np.clip(_true_prob(p, y), EPS, 1.0))


def clipped_rows(p, y):
    """True where the true class probability sits at or below EPS, so its log loss is the cap."""
    return _true_prob(p, y) <= EPS


def accuracy(p, y):
    return float(np.mean(np.argmax(p, axis=1) == np.asarray(y))) if len(y) else float("nan")


def macro_f1(p, y, n_classes=3):
    """Mean F1 over the classes present in y or predicted. A class absent from both is skipped."""
    y = np.asarray(y)
    if not len(y):
        return float("nan")
    pred = np.argmax(p, axis=1)
    f1 = []
    for c in range(n_classes):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        if tp + fp + fn == 0:
            continue
        f1.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1)) if f1 else float("nan")


def ece(p, y, n_bins=ECE_BINS):
    """Top label expected calibration error, equal width confidence bins."""
    y = np.asarray(y)
    if not len(y):
        return float("nan")
    p = np.asarray(p, dtype=np.float64)
    conf = p.max(axis=1)
    hit = (np.argmax(p, axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(hit[m].mean() - conf[m].mean())
    return float(total / len(y))


def per_source(values, src):
    u, inv = np.unique(src, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    cnt = np.bincount(inv)
    return dict(zip(u.tolist(), (sums / cnt).tolist()))


def source_avg(values, src):
    ps = per_source(values, src)
    return float(np.mean(list(ps.values()))) if ps else float("nan")


def prior_brier_skill(p_model, p_prior, y, src):
    """Brier skill over the training class prior, source averaged. Used only to describe precision (gate 5)."""
    return source_avg(brier_rows(p_prior, y), src) - source_avg(brier_rows(p_model, y), src)


def score_block(p, y, strong=None):
    """Every per source score used by the scorers, for one ensemble on one source."""
    out = {"n_votes": int(len(y)), "brier": float(brier_rows(p, y).mean()), "logloss": float(logloss_rows(p, y).mean()),
           "accuracy": accuracy(p, y), "macro_f1": macro_f1(p, y), "ece": ece(p, y),
           "clipped": int(clipped_rows(p, y).sum())}
    if strong is not None:
        strong = np.asarray(strong, dtype=bool)
        out["n_strong"] = int(strong.sum())
        out["strong_logloss"] = float(logloss_rows(p[strong], y[strong]).mean()) if strong.any() else float("nan")
        out["clipped_strong"] = int((clipped_rows(p, y) & strong).sum())
    return out
