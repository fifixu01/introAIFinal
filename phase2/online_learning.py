"""Scope item 3: online learning (AIMA 19.8.6).

Pretend the school only has 100 students' records at first, and new students keep showing up
in batches of 30. For each batch we predict first, *then* find out the real answers and learn
from them ("test-then-train"), so every prediction is on students the model hasn't seen.

Compared:
  static          - trained on the first 100 students, never updated
  online          - retrained on everyone seen so far after each batch
  weighted majority - AIMA's algorithm: the three online models vote, and whenever one of them
                      gets a student wrong its vote weight gets multiplied by BETA

Run from the repo root: .venv/bin/python -m phase2.online_learning
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score

from phase2.common import load_full, RESULTS_DIR
from phase2.stacking import BASE_MODELS

N_START = 100
BATCH = 30
BETA = 0.5
N_ORDERS = 10  # different random arrival orders, so one lucky ordering doesn't decide it


def run_stream(X, y, seed):
    order = np.random.default_rng(seed).permutation(len(X))
    X, y = X.iloc[order].reset_index(drop=True), y.iloc[order].reset_index(drop=True)

    preds = {}
    for name, model in BASE_MODELS.items():
        preds[f"{name} (static)"] = model(X[:N_START], y[:N_START], X[N_START:]) >= 0.5
        preds[f"{name} (online)"] = []
    preds["Weighted majority"] = []

    weights = np.ones(len(BASE_MODELS))
    for start in range(N_START, len(X), BATCH):
        batch = slice(start, start + BATCH)
        votes = np.column_stack([model(X[:start], y[:start], X[batch]) >= 0.5 for model in BASE_MODELS.values()])
        for j, name in enumerate(BASE_MODELS):
            preds[f"{name} (online)"].extend(votes[:, j])

        for vote, label in zip(votes, y[batch]):
            preds["Weighted majority"].append(weights @ vote >= weights.sum() / 2)
            weights[vote != label] *= BETA

    return {name: np.array(p, dtype=int) for name, p in preds.items()}, y[N_START:].values


def main():
    X, y = load_full()
    RESULTS_DIR.mkdir(exist_ok=True)

    batch_ends = list(range(BATCH, len(X) - N_START, BATCH)) + [len(X) - N_START]
    final, curves = [], []
    for seed in range(N_ORDERS):
        preds, truth = run_stream(X, y, seed)
        for name, p in preds.items():
            final.append({"model": name, "f1": f1_score(truth, p), "accuracy": accuracy_score(truth, p)})
            # scores on everything predicted so far, after each batch
            for n_seen in batch_ends:
                curves.append({
                    "model": name,
                    "students_predicted": n_seen,
                    "f1": f1_score(truth[:n_seen], p[:n_seen]),
                    "accuracy": accuracy_score(truth[:n_seen], p[:n_seen]),
                })

    summary = pd.DataFrame(final).groupby("model", sort=False).agg(["mean", "std"]).round(3)
    print(summary.to_string())
    summary.to_csv(RESULTS_DIR / "online_learning.csv")

    curves = pd.DataFrame(curves).groupby(["model", "students_predicted"], sort=False).mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric in zip(axes, ["accuracy", "f1"]):
        for name, group in curves.groupby("model", sort=False):
            style = "--" if "static" in name else "-"
            width = 3 if name == "Weighted majority" else 1.5
            ax.plot(group["students_predicted"], group[metric], style, linewidth=width, marker="o", markersize=3, label=name)
        ax.set_xlabel("new students predicted so far")
        ax.set_ylabel(f"cumulative {metric}")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Online vs. static models ({N_START} starting students, batches of {BATCH}, avg of {N_ORDERS} orders)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "online_learning.png", dpi=150)


if __name__ == "__main__":
    main()
