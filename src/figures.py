# figures for the results / fairness / ablation sections
# every function saves <name>.pdf and <name>.png in outputs/figures and copies them to paper/figures
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .config import FIG_DIR, ROOT, TAB_DIR, FPR_TARGET
from .plotstyle import SERIES, GREY, BLUE, ORANGE, save, use_paper_style

PAPER_FIG_DIR = ROOT / "paper" / "figures"


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    save(fig, str(FIG_DIR / name))
    for ext in ("pdf", "png"):
        shutil.copy(FIG_DIR / f"{name}.{ext}", PAPER_FIG_DIR / f"{name}.{ext}")


def cv_boxplot(models, names, name="cv_boxplots"):
    # fold-by-fold recall@5%FPR for every model (the 5 validation folds, months 1-5)
    use_paper_style()
    data, labels = [], []
    for m in models:
        f = TAB_DIR / f"cv_folds_{m}.csv"
        if f.exists():
            data.append(pd.read_csv(f)["recall_at_5fpr"].to_numpy())
            labels.append(names[m])
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.boxplot(data, tick_labels=labels, showmeans=True, widths=0.55,
               medianprops={"color": ORANGE}, meanprops={"marker": "d", "markerfacecolor": BLUE,
                                                         "markeredgecolor": BLUE})
    for i, d in enumerate(data, start=1):
        ax.scatter(np.full(len(d), i), d, s=8, color=GREY, zorder=3)
    ax.set_ylabel("Recall at 5% FPR")
    ax.set_xlabel("Model (5 forward-chaining folds)")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    _save(fig, name)


def learning_curve_months(models, names, name="learning_curve_months"):
    # recall on the validation month against the number of training months (fold k trains on months 0..k-1)
    use_paper_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for i, m in enumerate(models):
        f = TAB_DIR / f"cv_folds_{m}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f).sort_values("fold")
        ax.plot(d["fold"], d["recall_at_5fpr"], marker="o", ms=3, color=SERIES[i % len(SERIES)],
                label=names[m])
    ax.set_xlabel("Training months (fold k trains on months 0 to k-1)")
    ax.set_ylabel("Recall at 5% FPR")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6, frameon=False)
    _save(fig, name)


def roc_pr_curves(scores, names, fpr_target=FPR_TARGET, name="roc_pr_test"):
    # scores: {model: (y_true, score)} on the test months 6-7
    use_paper_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for i, (m, (y, s)) in enumerate(scores.items()):
        c = SERIES[i % len(SERIES)]
        fpr, tpr, _ = roc_curve(y, s)
        a1.plot(fpr, tpr, color=c, label=names[m])
        p, r, _ = precision_recall_curve(y, s)
        a2.plot(r, p, color=c, label=names[m])
    a1.axvline(fpr_target, color=GREY, ls="--", lw=0.9)
    a1.plot([0, 1], [0, 1], color=GREY, lw=0.6)
    a1.set_xlabel("False positive rate")
    a1.set_ylabel("True positive rate (recall)")
    a1.set_title("ROC, test months 6-7 (dashed = 5% FPR)")
    a1.legend(loc="lower right")
    a2.set_xlabel("Recall")
    a2.set_ylabel("Precision")
    a2.set_title("Precision-recall, test months 6-7")
    _save(fig, name)


def confusion_matrices(items, name="confusion_matrices"):
    # items: list of (title, tp, fp, fn, tn)
    use_paper_style()
    fig, axes = plt.subplots(1, len(items), figsize=(3.4 * len(items), 2.8))
    axes = np.atleast_1d(axes)
    for ax, (title, tp, fp, fn, tn) in zip(axes, items):
        cm = np.array([[tn, fp], [fn, tp]])
        ax.imshow(np.log10(cm + 1), cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=8,
                    color="white" if np.log10(v + 1) > 0.8 * np.log10(cm.max() + 1) else "black")
        ax.set_xticks([0, 1], ["not flagged", "flagged"])
        ax.set_yticks([0, 1], ["legitimate", "fraud"])
        ax.set_xlabel("Predicted (month-5 threshold)")
        ax.set_ylabel("True label")
        ax.set_title(title)
        ax.grid(False)
    _save(fig, name)


def importance_bar(names_, values, title, name, top=15, xlabel="Mean |SHAP value|"):
    use_paper_style()
    order = np.argsort(values)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(3.5, 0.22 * top + 0.9))
    ax.barh(np.array(names_)[order], np.array(values)[order], color=BLUE)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    _save(fig, name)


def fairness_bars(rows, name="fairness_groups"):
    # rows: DataFrame with Stage, Older_FPR, Younger_FPR, Older_Recall, Younger_Recall (fractions)
    use_paper_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x = np.arange(len(rows))
    w = 0.36
    for ax, col_o, col_y, yl in [(a1, "Older_FPR", "Younger_FPR", "False positive rate (%)"),
                                 (a2, "Older_Recall", "Younger_Recall", "Recall (%)")]:
        ax.bar(x - w / 2, rows[col_o] * 100, w, color=ORANGE, label="Age > 50")
        ax.bar(x + w / 2, rows[col_y] * 100, w, color=BLUE, label="Age <= 50")
        ax.set_xticks(x, rows["Stage"], rotation=15, ha="right")
        ax.set_ylabel(yl)
    a1.axhline(FPR_TARGET * 100, color=GREY, ls="--", lw=0.9)
    a1.legend()
    a1.set_title("FPR by age group (dashed = 5% target)")
    a2.set_title("Recall by age group")
    _save(fig, name)


def ablation_bars(abl, name, title):
    # abl: DataFrame from run_feature_group_ablation (recall_mean, recall_std, delta_recall)
    use_paper_style()
    d = abl[abl["ablation"] != "Full Model (All Features)"].copy()
    d = d.sort_values("delta_recall")
    fig, ax = plt.subplots(figsize=(3.5, 0.28 * len(d) + 0.9))
    ax.barh(d["ablation"], d["delta_recall"], xerr=d["recall_std"], color=ORANGE,
            error_kw={"lw": 0.8, "ecolor": GREY})
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("Change in recall at 5% FPR vs full model")
    ax.set_title(title)
    _save(fig, name)
