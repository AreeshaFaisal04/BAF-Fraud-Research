# error analysis: real misclassified cases of the best model on the test months
# (BAF is a privacy-preserving synthetic dataset, rows are identified by their row number only)
import numpy as np
import pandas as pd

from .data import ALL_FEATURES, numeric_features, categorical_features

SHOW_COLS = ["customer_age", "income", "credit_risk_score", "proposed_credit_limit",
             "name_email_similarity", "velocity_6h", "velocity_24h", "velocity_4w",
             "device_distinct_emails_8w", "session_length_in_minutes",
             "current_address_months_count", "bank_months_count",
             "employment_status", "housing_status", "device_os", "source", "payment_type"]


def error_table(df_rows, rows, y, scores, thr):
    """one row per test application: true label, score, decision and outcome (TP/FP/FN/TN)"""
    flag = (np.asarray(scores) > thr).astype(int)
    y = np.asarray(y)
    outcome = np.where((flag == 1) & (y == 1), "TP",
                       np.where((flag == 1) & (y == 0), "FP",
                                np.where((flag == 0) & (y == 1), "FN", "TN")))
    out = df_rows.copy()
    out["row"] = np.asarray(rows)
    out["y_true"], out["score"], out["flag"], out["outcome"] = y, np.asarray(scores), flag, outcome
    return out


def error_rates(err, by):
    """recall and FPR of the decisions inside each group of the column `by`"""
    rows = []
    for key, g in err.groupby(by):
        pos, neg = (g["y_true"] == 1).sum(), (g["y_true"] == 0).sum()
        rows.append({by: key, "n": len(g), "n_fraud": int(pos),
                     "recall": ((g.outcome == "TP").sum() / pos) if pos else np.nan,
                     "fpr": ((g.outcome == "FP").sum() / neg) if neg else np.nan,
                     "missed_fraud": int((g.outcome == "FN").sum()),
                     "false_alarms": int((g.outcome == "FP").sum())})
    return pd.DataFrame(rows)


def _deviation_notes(row, ref, features, k=3):
    # the k features where this case is most unusual compared with the reference group:
    # numeric -> robust z-score (median / MAD), categorical -> share of the reference group with this value
    notes = []
    for c in numeric_features(features):
        v, col = row[c], ref[c].dropna()
        if pd.isna(v) or len(col) < 5:
            continue
        mad = np.median(np.abs(col - col.median())) * 1.4826
        if mad > 0:
            notes.append((abs((v - col.median()) / mad), f"{c}={v:.3g} (z={(v - col.median()) / mad:+.1f})"))
    for c in categorical_features(features):
        share = (ref[c] == row[c]).mean()
        if share < 0.10:
            notes.append((3 + (0.10 - share) * 10, f"{c}={row[c]} ({share * 100:.1f}% of reference)"))
    notes.sort(key=lambda t: -t[0])
    return "; ".join(n for _, n in notes[:k])


def pick_examples(err, features=ALL_FEATURES, k=6):
    """
    confident false alarms (highest-scoring FP), confident misses (lowest-scoring FN) and
    borderline misses (FN just under the threshold). Each case also gets 'unusual_features':
    how it differs from caught fraud (for FN) or from normal applications (for FP).
    The explanation of each case is yours to write.
    """
    tp = err[err.outcome == "TP"]
    tn = err[err.outcome == "TN"]
    fp = err[err.outcome == "FP"].sort_values("score", ascending=False).head(k)
    fn_low = err[err.outcome == "FN"].sort_values("score").head(k)
    fn_border = err[err.outcome == "FN"].sort_values("score", ascending=False).head(k)
    parts = []
    for label, g, ref in [("confident false alarm", fp, tn), ("confident miss", fn_low, tp),
                          ("borderline miss", fn_border, tp)]:
        g = g.copy()
        g["case_type"] = label
        g["unusual_features"] = [_deviation_notes(r, ref, features) for _, r in g.iterrows()]
        parts.append(g)
    ex = pd.concat(parts)
    cols = ["case_type", "row", "month", "score", "y_true"] + [c for c in SHOW_COLS if c in ex.columns] \
           + ["unusual_features"]
    ex = ex[[c for c in cols if c in ex.columns]].reset_index(drop=True)
    ex["your_explanation"] = ""
    return ex


def missed_vs_caught_profile(err, features=ALL_FEATURES):
    """median of every numeric feature for missed fraud (FN), caught fraud (TP) and normal (TN) applications"""
    num = numeric_features(features)
    prof = err[err.outcome.isin(["FN", "TP", "TN"])].groupby("outcome")[num].median().T
    prof["FN_minus_TP"] = prof["FN"] - prof["TP"]
    prof["missing_share_FN"] = err[err.outcome == "FN"][num].isna().mean()
    return prof.sort_values("FN_minus_TP", key=lambda s: -s.abs())
