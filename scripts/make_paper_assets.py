# Builds the LaTeX tables for Member 3 and re-draws the two figures that only need the saved CV csv files.
# Run from the project root (the folder that contains src/ and outputs/):
#     python scripts/make_paper_assets.py
# Needs: pandas, matplotlib (pip install pandas matplotlib)
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import TAB_DIR
from src import figures as figs
NAMES = {"majority": "Majority class", "logreg": "Logistic regression", "rf": "Random forest", "lightgbm": "LightGBM", "catboost": "CatBoost", "mlp": "MLP"}

OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def pct(x):
    return f"{x * 100:.2f}"


# ---- fairness tables (one per audited model)
for f in sorted(TAB_DIR.glob("fairness_audit_*.csv")):
    m = f.stem.replace("fairness_audit_", "")
    t = pd.read_csv(f)
    for c in ["Overall_Recall", "Older_Recall", "Younger_Recall", "Older_FPR", "Younger_FPR"]:
        t[c] = t[c].map(pct)
    t["FPR_Ratio"] = t["FPR_Ratio"].map(lambda v: f"{v:.2f}")
    t = t[["Stage", "Overall_Recall", "Older_Recall", "Younger_Recall", "Older_FPR", "Younger_FPR", "FPR_Ratio"]]
    t.columns = ["Stage", "Overall rec.", "Older rec.", "Younger rec.", "Older FPR", "Younger FPR", "FPR ratio"]
    (OUT / f"fairness_table_{m}.tex").write_text(t.to_latex(index=False).replace("%", r"\%"))
    print("written", OUT / f"fairness_table_{m}.tex")

# ---- ablation tables (one per ablated model)
for f in sorted(TAB_DIR.glob("ablation_*.csv")):
    m = f.stem.replace("ablation_", "")
    a = pd.read_csv(f)
    t = a[["ablation", "n_features", "recall_mean", "recall_std", "delta_recall"]].copy()
    t["ablation"] = t["ablation"].str.replace("_", " ")   # a raw "_" breaks LaTeX text mode (e.g. "email_phone")
    t["Recall@5%FPR"] = t.apply(lambda r: f"{r.recall_mean:.3f} $\\pm$ {r.recall_std:.3f}", axis=1)
    t["Delta"] = t["delta_recall"].map(lambda v: f"{v:+.3f}")
    t = t[["ablation", "n_features", "Recall@5%FPR", "Delta"]]
    t.columns = ["Configuration", "No. features", "Recall@5%FPR", "Delta"]   # a raw "#" breaks LaTeX
    (OUT / f"ablation_table_{m}.tex").write_text(t.to_latex(index=False).replace("%", r"\%"))
    print("written", OUT / f"ablation_table_{m}.tex")

# ---- main results table (already created by scripts/04_results_table.py)
if (TAB_DIR / "results_table.tex").exists():
    shutil.copy(TAB_DIR / "results_table.tex", OUT / "results_table.tex")

# ---- figures that only need cv_folds_*.csv (also copied to paper/figures)
models = ["logreg", "rf", "lightgbm", "catboost", "mlp"]
figs.cv_boxplot(models, NAMES)
figs.learning_curve_months(models, NAMES)
print("figures re-drawn: cv_boxplots, learning_curve_months (outputs/figures and paper/figures)")
