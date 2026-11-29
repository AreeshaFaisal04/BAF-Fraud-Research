# SHAP & Error Analysis diagnostics module (Member 3)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from .config import FIG_DIR, SEED
from .plotstyle import save, use_paper_style

def analyze_prediction_errors(df_test, y_true, scores, flagged, features):
    """
    Categorizes test predictions into:
    - TP: Caught Fraud
    - TN: Correctly Cleared Legitimate
    - FP: Falsely Flagged Legitimate
    - FN: Missed Fraud (Fraudster Slipped Through)
    
    Returns profile comparison of FP vs TN and FN vs TP.
    """
    y_true = np.asarray(y_true)
    flagged = np.asarray(flagged)
    scores = np.asarray(scores)

    df_err = df_test.copy()
    df_err["y_true"] = y_true
    df_err["score"] = scores
    df_err["flagged"] = flagged

    conditions = [
        (df_err["flagged"] == 1) & (df_err["y_true"] == 1),
        (df_err["flagged"] == 0) & (df_err["y_true"] == 0),
        (df_err["flagged"] == 1) & (df_err["y_true"] == 0),
        (df_err["flagged"] == 0) & (df_err["y_true"] == 1),
    ]
    choices = ["TP", "TN", "FP", "FN"]
    df_err["error_category"] = np.select(conditions, choices, default="UNKNOWN")

    # Compute numerical summaries
    numeric_cols = [c for c in ["income", "customer_age", "credit_risk_score",
                                "proposed_credit_limit", "name_email_similarity",
                                "velocity_24h", "velocity_4w", "session_length_in_minutes"]
                    if c in df_err.columns]
    
    summary = df_err.groupby("error_category")[numeric_cols].median().T
    counts = df_err["error_category"].value_counts().to_dict()
    
    return df_err, summary, counts


def compute_shap_explanations(pipe, X_background, X_explain, feature_names=None, max_samples=500):
    """
    Computes KernelExplainer / Explainer SHAP values on scaled preprocessed inputs.
    """
    pre = pipe.named_steps["pre"]
    model = pipe.named_steps["model"]

    Z_bg = pre.transform(X_background.sample(min(len(X_background), 100), random_state=SEED))
    Z_exp = pre.transform(X_explain.sample(min(len(X_explain), max_samples), random_state=SEED))

    if hasattr(pre, "get_feature_names_out"):
        encoded_feature_names = pre.get_feature_names_out()
    else:
        encoded_feature_names = [f"feat_{i}" for i in range(Z_bg.shape[1])]

    explainer = shap.Explainer(model.predict_proba, Z_bg)
    shap_values = explainer(Z_exp)
    
    return shap_values, encoded_feature_names


def compute_shap_tree(pipe, X_explain, max_samples=2000, seed=SEED):
    """
    SHAP values for a tree model (LightGBM / CatBoost) with REAL feature names.
    Returns (shap_values, Z, feature_names) where Z is the preprocessed sample.
    """
    X = X_explain.sample(min(max_samples, len(X_explain)), random_state=seed)
    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    Z = pre.transform(X)
    names = list(pre.get_feature_names_out())
    sv = shap.TreeExplainer(model).shap_values(Z)
    if isinstance(sv, list):      # older shap versions: one array per class
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:              # newer shap versions: (rows, features, classes)
        sv = sv[:, :, 1]
    return sv, Z, names


def compute_shap_mlp(pipe, X_background, X_explain, n_background=100, n_explain=300, seed=SEED):
    """
    Model-agnostic SHAP for the MLP with REAL feature names (permutation explainer on the probabilities).
    Returns (shap_values, Z, feature_names).
    """
    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    names = list(pre.get_feature_names_out())
    Zb = pd.DataFrame(pre.transform(X_background.sample(min(n_background, len(X_background)), random_state=seed)),
                      columns=names)
    Ze = pd.DataFrame(pre.transform(X_explain.sample(min(n_explain, len(X_explain)), random_state=seed)),
                      columns=names)
    explainer = shap.Explainer(lambda z: model.predict_proba(z)[:, 1], Zb)
    sv = explainer(Ze)
    return np.asarray(sv.values), Ze.to_numpy(), names


def save_shap_summary(sv, Z, names, fname, title, max_display=15):
    """beeswarm summary plot with feature names, saved to outputs/figures and paper/figures"""
    import shutil
    from .figures import PAPER_FIG_DIR
    use_paper_style()
    plt.figure(figsize=(4.2, 0.28 * max_display + 1.2))
    shap.summary_plot(sv, Z, feature_names=names, max_display=max_display, show=False, plot_size=None)
    plt.title(title)
    fig = plt.gcf()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    save(fig, str(FIG_DIR / fname))
    for ext in ("pdf", "png"):
        shutil.copy(FIG_DIR / f"{fname}.{ext}", PAPER_FIG_DIR / f"{fname}.{ext}")
    mean_abs = np.abs(sv).mean(axis=0)
    return pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False).reset_index(drop=True)
