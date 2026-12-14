# Phase 2

Three extensions on top of Phase 1, all run on the full dataset (`datasets/student-mat.csv`, 395 students).
Run each from the repo root; results (CSVs + charts) land in `phase2/results/`.

```bash
pip install -r requirements.txt
python -m phase2.feature_selection   # ~1 min
python -m phase2.stacking            # ~2 min
python -m phase2.online_learning     # ~1 min
```

| Script | Scope item | Points |
|---|---|---|
| `feature_selection.py` | Feature selection (chi-squared, top k) | 1 |
| `stacking.py` | Stacking, AIMA 19.8.3 (our RF + GB + logistic regression, logistic regression on top) | 1 |
| `online_learning.py` | Online learning, AIMA 19.8.6 (test-then-train stream, weighted majority) | 2 |

`common.py` holds the shared stuff: loading the full data, the two Phase 1 models, and 5-fold cross-validation repeated 5 times.
