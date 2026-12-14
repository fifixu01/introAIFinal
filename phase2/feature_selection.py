"""Scope item 1: feature selection (chi-squared, keep the top k features).

Run from the repo root: .venv/bin/python -m phase2.feature_selection
"""
from functools import partial
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import SelectKBest, chi2

from phase2.common import load_full, gb_model, rf_model, cross_validate, summarize, RESULTS_DIR

K_VALUES = [5, 10, 15, 20, 30, "all"]
BEST_K = 10


def with_selection(model, k, X_train, y_train, X_test):
    # pick features using the training fold only, otherwise the test fold leaks into the choice
    selector = SelectKBest(chi2, k=k).fit(X_train, y_train)
    cols = X_train.columns[selector.get_support()]
    return model(X_train[cols], y_train, X_test[cols])


def main():
    X, y = load_full()
    RESULTS_DIR.mkdir(exist_ok=True)

    rows = []
    for k in K_VALUES:
        for name, model in [("Gradient Boosting", gb_model), ("Random Forest", rf_model)]:
            row = summarize(f"{name}, k={k}", cross_validate(partial(with_selection, model, k), X, y))
            rows.append({**row, "model": name, "k": k})
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "feature_selection.csv", index=False)

    # which features win on the whole dataset (just for the write-up, not used in scoring)
    scores = pd.Series(chi2(X, y)[0], index=X.columns).sort_values(ascending=False)
    print(f"\nTop {BEST_K} features by chi-squared:")
    print(scores.head(BEST_K).round(2).to_string())
    scores.head(BEST_K).to_csv(RESULTS_DIR / "top_features.csv", header=["chi2"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x_labels = [str(k) for k in K_VALUES]
    for name, group in results.groupby("model"):
        axes[0].errorbar(x_labels, group["f1"], yerr=group["f1_sd"], marker="o", capsize=3, label=name)
        axes[1].errorbar(x_labels, group["auc"], yerr=group["auc_sd"], marker="o", capsize=3, label=name)
    for ax, metric in zip(axes, ["F1", "ROC-AUC"]):
        ax.set_xlabel("number of features kept (k)")
        ax.set_ylabel(metric)
        ax.legend()
    fig.suptitle("Feature selection with chi-squared (5x5 cross-validation, full dataset)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "feature_selection.png", dpi=150)


if __name__ == "__main__":
    main()
