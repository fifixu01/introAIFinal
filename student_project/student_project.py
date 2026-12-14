# student_project/student_project.py
"""CS4100 Phase 1: predicting which students are at risk of failing (G3 < 10)."""

from pathlib import Path
import pandas as pd
import numpy as np
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parents[1]
GRADE_COLS = ["G1", "G2", "G3"]


# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """Load the student dataset as a DataFrame (mini CSV first, full one as a fallback)."""
    if path is None:
        candidates = [
            REPO_ROOT / "student-mat-mini.csv",
            REPO_ROOT / "datasets" / "student-mat-mini.csv",
            REPO_ROOT / "datasets" / "student-mat.csv",
            REPO_ROOT / "student-mat.csv",
        ]
        found = [p for p in candidates if p.exists()]
        if not found:
            raise FileNotFoundError(f"Couldn't find the dataset, looked in: {[str(p) for p in candidates]}")
        path = found[0]

    # the full UCI file uses ';' but the mini one uses ',', so just peek at the header
    with open(path) as f:
        sep = ";" if ";" in f.readline() else ","
    return pd.read_csv(path, sep=sep)


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    df = load_data()
    return {"mean_G3": df["G3"].mean(), "median_absences": df["absences"].median()}


def compute_correlations():
    return load_data().corr(numeric_only=True)


def preprocess_data(df):
    """Turn the raw table into all-numeric features scaled to [0,1], plus the at_risk target."""
    df = df.copy()
    at_risk = (df["G3"] < 10).astype(int)

    # grades basically give away the answer, so they can't be features (same for an existing at_risk column)
    X = df.drop(columns=GRADE_COLS + ["at_risk"], errors="ignore")

    # fill in any gaps instead of dropping rows, so at_risk still lines up with the original rows
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].fillna(X[col].median())
        else:
            X[col] = X[col].fillna(X[col].mode()[0])

    X = pd.get_dummies(X, drop_first=True, dtype=int)

    # min-max scaling; a column with one value would divide by zero, so it just becomes 0
    col_range = (X.max() - X.min()).replace(0, 1)
    X = (X - X.min()) / col_range

    X["at_risk"] = at_risk.values
    return X


# -------------------------
# Section B: Gradient Boosting Pipeline
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """Fit a Pipeline of (preprocessor -> GradientBoostingClassifier) and return it."""
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
    from sklearn.ensemble import GradientBoostingClassifier

    # works on preprocessed data (all numbers) and on raw data (still has text columns)
    preprocessor = ColumnTransformer([
        ("num", MinMaxScaler(), make_column_selector(dtype_include=np.number)),
        ("cat", OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude=np.number)),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=42)),
    ])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch)
# -------------------------
def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1 - np.sum(p ** 2)


class DecisionTree:
    def __init__(self, max_depth=None, max_features=None, random_state=None):
        self.max_depth = max_depth
        self.max_features = max_features
        self.rng = np.random.default_rng(random_state)
        self.tree = None

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.tree = self._build(X, y, depth=0)
        return self

    def _build(self, X, y, depth):
        # a node is either a leaf {"label": ...} or a split {"feature", "threshold", "left", "right"}
        majority = Counter(y).most_common(1)[0][0]
        if len(set(y)) == 1 or (self.max_depth is not None and depth >= self.max_depth):
            return {"label": majority}

        feature, threshold = self._best_split(X, y)
        if feature is None:
            return {"label": majority}

        left = X[:, feature] <= threshold
        return {
            "feature": feature,
            "threshold": threshold,
            "left": self._build(X[left], y[left], depth + 1),
            "right": self._build(X[~left], y[~left], depth + 1),
        }

    def _best_split(self, X, y):
        n_features = X.shape[1]
        features = range(n_features)
        # random forests only look at a random handful of features per split, keeps the trees different
        if self.max_features is not None:
            features = self.rng.choice(n_features, size=min(self.max_features, n_features), replace=False)

        best_feature, best_threshold, best_score = None, None, gini(y)
        for f in features:
            values = np.unique(X[:, f])
            for threshold in (values[:-1] + values[1:]) / 2:
                left = X[:, f] <= threshold
                score = (left.sum() * gini(y[left]) + (~left).sum() * gini(y[~left])) / len(y)
                if score < best_score:
                    best_feature, best_threshold, best_score = f, threshold, score
        return best_feature, best_threshold

    def predict(self, X):
        return np.array([self._predict_row(row) for row in np.asarray(X, dtype=float)])

    def _predict_row(self, row):
        node = self.tree
        while "label" not in node:
            node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
        return node["label"]


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        n = self.sample_size or len(X)
        max_features = max(1, int(np.sqrt(X.shape[1])))

        self.trees = []
        for _ in range(self.n_estimators):
            # bootstrap: pick n rows *with* replacement, so each tree sees a slightly different dataset
            idx = rng.integers(0, len(X), size=n)
            tree = DecisionTree(self.max_depth, max_features, random_state=rng.integers(1_000_000))
            self.trees.append(tree.fit(X[idx], y[idx]))
        return self

    def predict(self, X):
        votes = np.array([tree.predict(X) for tree in self.trees])
        # majority vote down each column (one column per row of X)
        return np.array([Counter(col).most_common(1)[0][0] for col in votes.T])

    def predict_proba(self, X):
        # share of trees voting "at risk", handy for ROC-AUC
        votes = np.array([tree.predict(X) for tree in self.trees])
        p1 = (votes == 1).mean(axis=0)
        return np.column_stack([1 - p1, p1])
