"""Tabular panel (doc 16 section 7). Class prior, L2 multinomial logistic regression and LightGBM.

Each component trains on one inner fold's training rows for one arm and is scored on that fold's
unfiltered validation group with the source averaged Brier score. LightGBM stops early on that score.
Logistic regression uses training fitted median imputation, scaling and missingness indicators.
LightGBM uses native missing values, except that a column with no missing value in the training rows is
filled with its training median at prediction, so a model that never saw a gap does not guess a direction."""
import warnings

import numpy as np

from .metrics import brier_rows, source_avg

warnings.filterwarnings("ignore", category=UserWarning)


def lr_design(x, med, mu, sd):
    miss = np.isnan(x)
    xi = (np.where(miss, med, x) - mu) / sd
    return np.hstack([xi, miss.astype(np.float64)])


def fit_prior(y, w):
    p = np.bincount(y, weights=w, minlength=3).astype(float)
    return p / p.sum()


def run_component(task):
    """One tabular component, all settings of one model family. Runs in a worker process."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression

    x, y, src = task["x"], task["y"], task["src"]
    tr, va, te = task["train_idx"], task["val_idx"], task["test_idx"]
    w = task["weights"]
    w = np.ones(len(tr)) if w is None else np.asarray(w, float) / np.mean(w)
    fam = task["family"]
    results = []
    if fam == "prior":
        p = fit_prior(y[tr], w)
        vb = source_avg(brier_rows(np.tile(p, (len(va), 1)), y[va]), src[va])
        results.append({"setting": 0, "val_brier": vb, "test_prob": np.tile(p, (len(te), 1)).astype(np.float32),
                        "extra": {}})
    elif fam == "logreg":
        xt = x[tr]
        med = np.nanmedian(np.where(np.isnan(xt).all(axis=0), 0.0, xt), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        xi = np.where(np.isnan(xt), med, xt)
        mu, sd = xi.mean(0), xi.std(0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        Xt, Xv, Xe = (lr_design(x[i], med, mu, sd) for i in (tr, va, te))
        for s, C in enumerate(task["settings"]):
            m = LogisticRegression(C=C, max_iter=task["max_iter"])
            m.fit(Xt, y[tr], sample_weight=w)
            pv = _full_proba(m, Xv)
            results.append({"setting": s, "val_brier": source_avg(brier_rows(pv, y[va]), src[va]),
                            "test_prob": _full_proba(m, Xe).astype(np.float32), "extra": {"C": C}})
    elif fam == "lgbm":
        xt = x[tr]
        nan_free = ~np.isnan(xt).any(axis=0)
        med = np.nanmedian(np.where(np.isnan(xt).all(axis=0), 0.0, xt), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)

        def prep(z):
            z = z.copy()
            for j in np.where(nan_free)[0]:
                z[np.isnan(z[:, j]), j] = med[j]
            return z
        Xv, Xe = prep(x[va]), prep(x[te])
        yv, sv = y[va], src[va]

        def sbrier(preds, dataset):
            pr = preds.reshape(len(yv), 3) if preds.ndim == 1 else preds
            return "sbrier", source_avg(brier_rows(pr, yv), sv), False
        for s, st in enumerate(task["settings"]):
            params = {"objective": "multiclass", "num_class": 3, "learning_rate": task["learning_rate"],
                      "num_leaves": st["num_leaves"], "min_data_in_leaf": st["min_data_in_leaf"],
                      "metric": "None", "verbose": -1, "num_threads": task.get("threads", 1),
                      "seed": task["seed"], "deterministic": True, "force_col_wise": True}
            dtr = lgb.Dataset(xt, label=y[tr], weight=w, free_raw_data=False)
            dva = lgb.Dataset(Xv, label=yv, reference=dtr)
            bst = lgb.train(params, dtr, num_boost_round=task["max_rounds"], valid_sets=[dva],
                            feval=sbrier, callbacks=[lgb.early_stopping(task["early_stopping"], verbose=False)])
            it = bst.best_iteration or task["max_rounds"]
            pv = bst.predict(Xv, num_iteration=it)
            results.append({"setting": s, "val_brier": source_avg(brier_rows(pv, yv), sv),
                            "test_prob": bst.predict(Xe, num_iteration=it).astype(np.float32),
                            "extra": {"rounds": int(it), **st}})
    return {"key": task["key"], "results": results}


def _full_proba(m, X):
    p = np.zeros((len(X), 3))
    p[:, m.classes_] = m.predict_proba(X)
    return p
