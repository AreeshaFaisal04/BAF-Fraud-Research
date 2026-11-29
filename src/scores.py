# scores of a model on month 5 (threshold month) and months 6-7, cached as csv
# (the big score files are not committed, they are re-created by this function)
import json

import numpy as np
import pandas as pd

from .config import TAB_DIR, TARGET
from .data import ALL_FEATURES
from .experiment import final_test
from .folds import final_split
from .metrics import threshold_at_fpr

ALL_MODELS = ["majority", "logreg", "rf", "lightgbm", "catboost", "mlp"]
NAMES = {"majority": "Majority class", "logreg": "Logistic regression", "rf": "Random forest",
         "lightgbm": "LightGBM", "catboost": "CatBoost", "mlp": "MLP"}


def load_params(name):
    f = TAB_DIR / f"best_params_{name}.json"
    if not f.exists():
        return {}
    with open(f) as fh:
        return json.load(fh)


def get_scores(name, df, force=False, keep_pipe=False, seed=None):
    """
    Returns a dict with the scores of the final model (fit on months 0-4):
      y_m5, s_m5          month 5  (threshold month)
      y_test, s_test      months 6-7
      test_rows           row positions of months 6-7 in df
      thr                 5% FPR threshold picked on month 5
      pipe                fitted pipeline (None when the scores came from the cache)
    Scores are cached in test_scores_<name>.csv / m5_scores_<name>.csv.
    seed != None refits with another seed and is never cached (used for the seed check).
    """
    idx = final_split(df)
    f_test = TAB_DIR / f"test_scores_{name}.csv"
    f_m5 = TAB_DIR / f"m5_scores_{name}.csv"
    y = df[TARGET].to_numpy()

    if f_test.exists() and f_m5.exists() and not force and not keep_pipe and seed is None:
        t = pd.read_csv(f_test)
        m5 = pd.read_csv(f_m5)
        # guard: the cached rows must be the same rows as the current split
        if np.array_equal(t["row"].to_numpy(), idx["test_m6_7"]) and \
                np.array_equal(m5["row"].to_numpy(), idx["threshold"]):
            s_m5 = m5["score"].to_numpy()
            return {"y_m5": y[idx["threshold"]], "s_m5": s_m5,
                    "y_test": t["y_true"].to_numpy(), "s_test": t["score"].to_numpy(),
                    "test_rows": idx["test_m6_7"], "m5_rows": idx["threshold"],
                    "thr": threshold_at_fpr(y[idx["threshold"]], s_m5), "pipe": None}

    kw = {} if seed is None else {"seed": seed}
    metrics, test_scores, pipe = final_test(name, load_params(name), df, **kw)
    m5_rows = idx["threshold"]
    s_m5 = pipe.predict_proba(df.iloc[m5_rows][ALL_FEATURES])[:, 1]
    if seed is None:   # only the default seed is cached
        metrics["model"] = name
        metrics.to_csv(TAB_DIR / f"test_{name}.csv", index=False)
        test_scores.to_csv(f_test, index=False)
        pd.DataFrame({"row": m5_rows, "y_true": y[m5_rows], "score": s_m5}).to_csv(f_m5, index=False)
    return {"y_m5": y[m5_rows], "s_m5": s_m5,
            "y_test": test_scores["y_true"].to_numpy(), "s_test": test_scores["score"].to_numpy(),
            "test_rows": idx["test_m6_7"], "m5_rows": m5_rows,
            "thr": threshold_at_fpr(y[m5_rows], s_m5), "pipe": pipe,
            "metrics": metrics}


def best_model_by_cv(candidates=("logreg", "rf", "lightgbm", "catboost", "mlp")):
    # model with the highest mean CV recall, plus every candidate's std (to judge the lead)
    rows = []
    for m in candidates:
        f = TAB_DIR / f"cv_folds_{m}.csv"
        if f.exists():
            d = pd.read_csv(f)["recall_at_5fpr"]
            rows.append({"model": m, "cv_recall_mean": d.mean(), "cv_recall_std": d.std(ddof=1)})
    t = pd.DataFrame(rows).sort_values("cv_recall_mean", ascending=False).reset_index(drop=True)
    return t.loc[0, "model"], t
