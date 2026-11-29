# Ablation study module (Member 3)
# Tests the contribution of individual feature groups and architectural choices
import pandas as pd
from .config import SEED, TARGET
from .data import ALL_FEATURES, FEATURE_GROUPS, features_without
from .experiment import run_cv, fit_predict, final_test

def run_feature_group_ablation(model_name, best_params, df):
    """
    Ablates one feature group at a time to measure drop in Recall@5%FPR and ROC-AUC.
    Groups: applicant, address, email_phone, velocity, credit_banking, device_session.
    """
    results = []
    
    # 1. Full model baseline
    print("Running full feature baseline...")
    cv_full = run_cv(model_name, best_params, df, features=ALL_FEATURES)
    results.append({
        "ablation": "Full Model (All Features)",
        "features_dropped": "None",
        "n_features": len(ALL_FEATURES),
        "recall_mean": cv_full["recall_at_5fpr"].mean(),
        "recall_std": cv_full["recall_at_5fpr"].std(ddof=1),
        "roc_auc_mean": cv_full["roc_auc"].mean(),
        "roc_auc_std": cv_full["roc_auc"].std(ddof=1),
        "pr_auc_mean": cv_full["pr_auc"].mean(),
        "pr_auc_std": cv_full["pr_auc"].std(ddof=1),
    })

    # 2. Drop each feature group
    for grp_name in FEATURE_GROUPS.keys():
        print(f"Ablating group: {grp_name}...")
        feats = features_without(groups_to_drop=(grp_name,))
        cv_grp = run_cv(model_name, best_params, df, features=feats)
        results.append({
            "ablation": f"Drop {grp_name}",
            "features_dropped": grp_name,
            "n_features": len(feats),
            "recall_mean": cv_grp["recall_at_5fpr"].mean(),
            "recall_std": cv_grp["recall_at_5fpr"].std(ddof=1),
            "roc_auc_mean": cv_grp["roc_auc"].mean(),
            "roc_auc_std": cv_grp["roc_auc"].std(ddof=1),
            "pr_auc_mean": cv_grp["pr_auc"].mean(),
            "pr_auc_std": cv_grp["pr_auc"].std(ddof=1),
        })

    # 3. Component ablation: Without missingness indicators
    print("Ablating missing indicators...")
    cv_no_ind = run_cv(model_name, best_params, df, features=ALL_FEATURES, missing_indicators=False)
    results.append({
        "ablation": "No Missing Indicators",
        "features_dropped": "MissingIndicators",
        "n_features": len(ALL_FEATURES),
        "recall_mean": cv_no_ind["recall_at_5fpr"].mean(),
        "recall_std": cv_no_ind["recall_at_5fpr"].std(ddof=1),
        "roc_auc_mean": cv_no_ind["roc_auc"].mean(),
        "roc_auc_std": cv_no_ind["roc_auc"].std(ddof=1),
        "pr_auc_mean": cv_no_ind["pr_auc"].mean(),
        "pr_auc_std": cv_no_ind["pr_auc"].std(ddof=1),
    })

    res_df = pd.DataFrame(results)
    base_rec = res_df.loc[res_df["ablation"] == "Full Model (All Features)", "recall_mean"].values[0]
    res_df["delta_recall"] = res_df["recall_mean"] - base_rec
    return res_df
