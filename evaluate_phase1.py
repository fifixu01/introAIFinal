"""Prints validation F1 and ROC-AUC for both Phase 1 models.

Run with: .venv/bin/python evaluate_phase1.py [path/to/data.csv]
"""
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, roc_auc_score

from student_project import load_data, preprocess_data, train_gb_pipeline, RandomForest

df = load_data(sys.argv[1] if len(sys.argv) > 1 else None)
proc = preprocess_data(df)
X, y = proc.drop(columns=["at_risk"]), proc["at_risk"]
print(f"{len(df)} students, {y.mean():.0%} at risk, {X.shape[1]} features")

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
gb = train_gb_pipeline(X_train, y_train)
rf = RandomForest(n_estimators=50, max_depth=6, random_state=42).fit(X_train.values, y_train.values)

for name, model, data in [("Dummy", dummy, X_val), ("Gradient Boosting", gb, X_val), ("Random Forest", rf, X_val.values)]:
    f1 = f1_score(y_val, model.predict(data), zero_division=0)
    auc = roc_auc_score(y_val, model.predict_proba(data)[:, 1])
    print(f"{name:18s} F1 = {f1:.3f}   ROC-AUC = {auc:.3f}")
