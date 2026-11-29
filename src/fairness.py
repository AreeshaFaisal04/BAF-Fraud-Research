# Fairness audit & intervention module (Member 3 - RQ3)
# Protected attribute: customer_age > 50 (older) vs customer_age <= 50 (younger)
import numpy as np
import pandas as pd
from .metrics import evaluate, threshold_at_fpr, confusion_at
from .config import FPR_TARGET

AGE_THRESHOLD = 50

def split_by_age_group(df, age_threshold=AGE_THRESHOLD):
    """Returns boolean mask where True corresponds to older group (age > age_threshold)."""
    age = df["customer_age"].to_numpy()
    return age > age_threshold


def audit_fairness(y_true, scores, is_older, global_thr=None, fpr_target=FPR_TARGET):
    """
    Computes performance metrics across protected groups:
    - Group Older (age > 50)
    - Group Younger (age <= 50)
    
    Evaluates:
    - Recall (TPR / Equal Opportunity)
    - False Positive Rate (Predictive Equality)
    - Positive Rate (Selection Rate / Demographic Parity)
    - Disparate Impact Ratio = SelectionRate(Older) / SelectionRate(Younger)
    - Equal Opportunity Difference = TPR(Older) - TPR(Younger)
    - Predictive Equality Difference = FPR(Older) - FPR(Younger)
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    is_older = np.asarray(is_older, dtype=bool)
    is_younger = ~is_older

    if global_thr is None:
        global_thr = threshold_at_fpr(y_true, scores, fpr=fpr_target)

    # Global
    m_all = evaluate(y_true, scores, thr=global_thr)
    pred_all = (scores > global_thr).astype(int)
    sr_all = np.mean(pred_all)

    # Older group (age > 50)
    m_old = evaluate(y_true[is_older], scores[is_older], thr=global_thr)
    pred_old = (scores[is_older] > global_thr).astype(int)
    sr_old = np.mean(pred_old) if len(pred_old) > 0 else 0.0

    # Younger group (age <= 50)
    m_yng = evaluate(y_true[is_younger], scores[is_younger], thr=global_thr)
    pred_yng = (scores[is_younger] > global_thr).astype(int)
    sr_yng = np.mean(pred_yng) if len(pred_yng) > 0 else 0.0

    # Disparate impact ratio
    di_ratio = (sr_old / sr_yng) if sr_yng > 0 else np.nan
    eod = m_old["recall_at_5fpr"] - m_yng["recall_at_5fpr"]
    ped = m_old["fpr"] - m_yng["fpr"]
    fpr_ratio = (m_old["fpr"] / m_yng["fpr"]) if m_yng["fpr"] > 0 else np.nan   # RQ3: FPR ratio

    return {
        "global_threshold": global_thr,
        "overall_recall": m_all["recall_at_5fpr"],
        "overall_fpr": m_all["fpr"],
        "older_count": int(np.sum(is_older)),
        "younger_count": int(np.sum(is_younger)),
        "older_fraud_rate": float(np.mean(y_true[is_older])),
        "younger_fraud_rate": float(np.mean(y_true[is_younger])),
        # Older metrics
        "older_recall": m_old["recall_at_5fpr"],
        "older_fpr": m_old["fpr"],
        "older_precision": m_old["precision"],
        "older_selection_rate": sr_old,
        # Younger metrics
        "younger_recall": m_yng["recall_at_5fpr"],
        "younger_fpr": m_yng["fpr"],
        "younger_precision": m_yng["precision"],
        "younger_selection_rate": sr_yng,
        # Fairness disparity gaps
        "disparate_impact_ratio": di_ratio,
        "equal_opportunity_diff": eod,
        "predictive_equality_diff": ped,
        "fpr_ratio": fpr_ratio,
    }


def predictive_equality_thresholds(y_cal, scores_cal, is_older_cal,
                                   y_eval, scores_eval, is_older_eval,
                                   fpr_target=FPR_TARGET):
    """
    Post-processing fairness correction (predictive equality = equal FPR across groups).

    Group-specific thresholds are chosen on the CALIBRATION rows only (month 5, the same
    month that fixes the global threshold) so that each age group has `fpr_target` FPR there.
    The thresholds are then applied unchanged to the EVALUATION rows (months 6-7).
    The FPR realised on the evaluation rows will therefore drift away from the target,
    exactly as the global threshold does; nothing is tuned on the test months.
    """
    y_cal = np.asarray(y_cal)
    scores_cal = np.asarray(scores_cal)
    is_older_cal = np.asarray(is_older_cal, dtype=bool)
    y_eval = np.asarray(y_eval)
    scores_eval = np.asarray(scores_eval)
    is_older_eval = np.asarray(is_older_eval, dtype=bool)

    # 1) thresholds from month 5 only
    thr_older = threshold_at_fpr(y_cal[is_older_cal], scores_cal[is_older_cal], fpr=fpr_target)
    thr_younger = threshold_at_fpr(y_cal[~is_older_cal], scores_cal[~is_older_cal], fpr=fpr_target)

    # 2) apply them to the test months
    flagged = np.where(is_older_eval, scores_eval > thr_older, scores_eval > thr_younger).astype(int)

    def rates(mask):
        tp, fp, fn, tn = confusion_at(y_eval[mask], flagged[mask], 0)  # flagged is already 0/1
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        return tp, fp, fn, tn, rec, fpr

    o = rates(is_older_eval)
    y_ = rates(~is_older_eval)
    tot_tp, tot_fp, tot_fn, tot_tn = (o[0] + y_[0]), (o[1] + y_[1]), (o[2] + y_[2]), (o[3] + y_[3])
    tot_rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    tot_fpr = tot_fp / (tot_fp + tot_tn) if (tot_fp + tot_tn) else 0.0

    return {
        "thr_older": thr_older,
        "thr_younger": thr_younger,
        "mitigated_overall_recall": tot_rec,
        "mitigated_overall_fpr": tot_fpr,
        "mitigated_older_recall": o[4],
        "mitigated_older_fpr": o[5],
        "mitigated_younger_recall": y_[4],
        "mitigated_younger_fpr": y_[5],
        "mitigated_eod": o[4] - y_[4],
        "mitigated_ped": o[5] - y_[5],
        "flagged": flagged,
    }


def _rates(flag, y, mask):
    # recall and fpr of the rows in mask for the 0/1 predictions in flag
    yy, ff = y[mask], flag[mask]
    pos, neg = (yy == 1).sum(), (yy == 0).sum()
    rec = ((ff == 1) & (yy == 1)).sum() / pos if pos else np.nan
    fpr = ((ff == 1) & (yy == 0)).sum() / neg if neg else np.nan
    return rec, fpr


def bootstrap_fairness(y, scores, is_older, thr_global, thr_older, thr_younger,
                       n_boot=300, seed=42):
    """
    95% bootstrap intervals (rows resampled with replacement) for the fairness numbers on the test months.
    The thresholds are fixed (they were picked on month 5), only the test rows are resampled.
    The older group has few fraud cases, so its recall interval is wide: report this as a threat to validity.
    """
    y = np.asarray(y)
    scores = np.asarray(scores)
    older = np.asarray(is_older, dtype=bool)
    pre = (scores > thr_global).astype(int)
    post = np.where(older, scores > thr_older, scores > thr_younger).astype(int)
    rng = np.random.default_rng(seed)
    n = len(y)

    def stats(ix):
        yb, ob, pr, po = y[ix], older[ix], pre[ix], post[ix]
        out = {}
        for tag, fl in [("pre", pr), ("post", po)]:
            ro, fo = _rates(fl, yb, ob)
            ry, fy = _rates(fl, yb, ~ob)
            ra, fa = _rates(fl, yb, np.ones(len(yb), dtype=bool))
            out[f"older_recall_{tag}"] = ro
            out[f"younger_recall_{tag}"] = ry
            out[f"older_fpr_{tag}"] = fo
            out[f"younger_fpr_{tag}"] = fy
            out[f"fpr_ratio_{tag}"] = fo / fy if fy else np.nan
            out[f"overall_recall_{tag}"] = ra
        out["overall_recall_cost"] = out["overall_recall_post"] - out["overall_recall_pre"]
        out["older_recall_cost"] = out["older_recall_post"] - out["older_recall_pre"]
        return out

    point = stats(np.arange(n))
    boots = [stats(rng.integers(0, n, n)) for _ in range(n_boot)]
    rows = []
    for k, v in point.items():
        b = np.array([d[k] for d in boots], dtype=float)
        rows.append({"metric": k, "estimate": v,
                     "ci_low": np.nanpercentile(b, 2.5), "ci_high": np.nanpercentile(b, 97.5)})
    return pd.DataFrame(rows)
