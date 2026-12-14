"""Scope item 2: stacking (AIMA 19.8.3).

Our random forest, gradient boosting and a logistic regression each make a prediction,
then a small logistic regression (the "meta" model) learns how much to trust each one.
Everything uses the top-10 chi-squared features from feature_selection.py.

Run from the repo root: .venv/bin/python -m phase2.stacking
"""
from functools import partial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from phase2.common import load_full, gb_model, rf_model, cross_validate, summarize, RESULTS_DIR
from phase2.feature_selection import with_selection, BEST_K


def logreg_model(X_train, y_train, X_test):
    return LogisticRegression(max_iter=1000).fit(X_train, y_train).predict_proba(X_test)[:, 1]


BASE_MODELS = {
    "Random Forest": partial(with_selection, rf_model, BEST_K),
    "Gradient Boosting": partial(with_selection, gb_model, BEST_K),
    "Logistic Regression": partial(with_selection, logreg_model, BEST_K),
}


def base_predictions(X_train, y_train, X_test):
    return np.column_stack([model(X_train, y_train, X_test) for model in BASE_MODELS.values()])


def average_model(X_train, y_train, X_test):
    return base_predictions(X_train, y_train, X_test).mean(axis=1)


def stacked_model(X_train, y_train, X_test, balanced=False):
    # the meta model has to learn from predictions on rows the base models *didn't* train on,
    # otherwise it just learns to trust whichever model memorized the training set best
    oof = np.zeros((len(X_train), len(BASE_MODELS)))
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, val in inner.split(X_train, y_train):
        oof[val] = base_predictions(X_train.iloc[train], y_train.iloc[train], X_train.iloc[val])

    # only a third of students are at risk, so a plain meta model rarely goes over 0.5;
    # "balanced" counts each at-risk student more so it actually flags them
    meta = LogisticRegression(class_weight="balanced" if balanced else None).fit(oof, y_train)
    return meta.predict_proba(base_predictions(X_train, y_train, X_test))[:, 1]


def main():
    X, y = load_full()
    RESULTS_DIR.mkdir(exist_ok=True)

    models = {
        **BASE_MODELS,
        "Simple average": average_model,
        "Stacked": stacked_model,
        "Stacked (balanced meta)": partial(stacked_model, balanced=True),
    }
    results = pd.DataFrame([summarize(name, cross_validate(model, X, y)) for name, model in models.items()])
    results.to_csv(RESULTS_DIR / "stacking.csv", index=False)

    # meta model weights on the whole dataset, so the report can say who it trusts most
    oof = np.zeros((len(X), len(BASE_MODELS)))
    for train, val in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y):
        oof[val] = base_predictions(X.iloc[train], y.iloc[train], X.iloc[val])
    weights = pd.Series(LogisticRegression().fit(oof, y).coef_[0], index=list(BASE_MODELS))
    print("\nMeta model weights:")
    print(weights.round(3).to_string())
    weights.to_csv(RESULTS_DIR / "stacking_weights.csv", header=["weight"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in [(axes[0], "f1", "F1"), (axes[1], "auc", "ROC-AUC")]:
        ax.bar(results["model"], results[metric], yerr=results[f"{metric}_sd"], capsize=3,
               color=["#999"] * len(BASE_MODELS) + ["#6a9fd4", "#2b6cb0", "#1a365d"])
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Stacking vs. the individual models (5x5 cross-validation, top-10 features)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "stacking.png", dpi=150)


if __name__ == "__main__":
    main()
