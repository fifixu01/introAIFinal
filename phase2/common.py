"""Shared bits for Phase 2: the full dataset, the base models, and repeated cross-validation."""
from pathlib import Path
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score

from student_project import load_data, preprocess_data, train_gb_pipeline, RandomForest

FULL_DATA = Path(__file__).resolve().parents[1] / "datasets" / "student-mat.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_full():
    proc = preprocess_data(load_data(FULL_DATA))
    return proc.drop(columns=["at_risk"]), proc["at_risk"]


# each model takes (X_train, y_train, X_test) and gives back P(at risk) for X_test
def gb_model(X_train, y_train, X_test):
    return train_gb_pipeline(X_train, y_train).predict_proba(X_test)[:, 1]


def rf_model(X_train, y_train, X_test):
    rf = RandomForest(n_estimators=50, max_depth=6, random_state=42).fit(X_train.values, y_train.values)
    return rf.predict_proba(X_test.values)[:, 1]


def cross_validate(model, X, y, n_repeats=5):
    """5-fold CV repeated a few times, since one 70/30 split on 395 students is pretty noisy.
    Returns an array of (f1, roc_auc) per fold."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=42)
    scores = []
    for train, test in cv.split(X, y):
        p = model(X.iloc[train], y.iloc[train], X.iloc[test])
        scores.append((f1_score(y.iloc[test], p >= 0.5), roc_auc_score(y.iloc[test], p)))
    return np.array(scores)


def summarize(name, scores):
    f1, auc = scores.mean(axis=0)
    f1_sd, auc_sd = scores.std(axis=0)
    print(f"{name:32s} F1 {f1:.3f} ± {f1_sd:.3f}   AUC {auc:.3f} ± {auc_sd:.3f}")
    return {"model": name, "f1": f1, "f1_sd": f1_sd, "auc": auc, "auc_sd": auc_sd}
