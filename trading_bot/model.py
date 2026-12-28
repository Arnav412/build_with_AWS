"""Train, tune, compare and export Logistic Regression and Random Forest."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import HORIZON, LABELS

CANDIDATES = {
    "Logistic Regression": [{"alpha": a} for a in (100.0, 10.0, 1.0)],
    "Random Forest": [
        {"max_depth": d, "min_samples_leaf": leaf}
        for d in (5, 8) for leaf in (100, 400)
    ],
}


def make_model(name: str, params: dict):
    if name == "Logistic Regression":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", **params)),
        ])
    return RandomForestClassifier(
        n_estimators=120, class_weight="balanced_subsample", max_features="sqrt",
        max_samples=0.5, n_jobs=-1, random_state=42, **params,
    )


def time_split(df: pd.DataFrame, test_days: int = 504):
    """Split by date, dropping the HORIZON days whose labels reach into the test period."""
    dates = np.sort(df["date"].unique())
    start = len(dates) - test_days
    train = df[df["date"] < dates[start - HORIZON]]
    test = df[df["date"] >= dates[start]]
    return train, test


def walk_forward_folds(df: pd.DataFrame, n_folds: int = 3):
    """Expanding-window folds over dates, each with the same purge gap."""
    dates = np.sort(df["date"].unique())
    size = len(dates) // (n_folds + 1)
    for k in range(1, n_folds + 1):
        fit = df[df["date"] < dates[k * size - HORIZON]]
        upper = df["date"] < dates[(k + 1) * size] if k < n_folds else True
        val = df[(df["date"] >= dates[k * size]) & upper]
        yield fit, val


def tune(name: str, train: pd.DataFrame, features: list[str]):
    """Return (best params, mean walk-forward macro F1)."""
    scored = []
    for params in CANDIDATES[name]:
        scores = [
            f1_score(val["label"],
                     make_model(name, params).fit(fit[features], fit["label"]).predict(val[features]),
                     average="macro")
            for fit, val in walk_forward_folds(train)
        ]
        scored.append((float(np.mean(scores)), params))
        print(f"  {name} {params}: CV macro F1 = {scored[-1][0]:.4f}")
    best_score, best_params = max(scored, key=lambda s: s[0])
    return best_params, best_score


def evaluate(y_true, y_pred) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": precision,
            "recall": recall, "f1": f1}


def export_model(model, features: list[str]) -> dict:
    """Serialise a fitted model to plain JSON so Lambda needs no dependencies."""
    if isinstance(model, Pipeline):
        scale, clf = model.named_steps["scale"], model.named_steps["clf"]
        return {"kind": "logistic", "features": features, "classes": clf.classes_.tolist(),
                "mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(),
                "coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist()}
    trees = []
    for estimator in model.estimators_:
        t = estimator.tree_
        nodes = []
        for i in range(t.node_count):
            if t.children_left[i] == -1:
                value = t.value[i][0]
                nodes.append([round(float(v), 6) for v in value / value.sum()])
            else:
                # Round-trip through repr keeps thresholds exact.
                nodes.append([int(t.feature[i]), float(t.threshold[i]),
                              int(t.children_left[i]), int(t.children_right[i])])
        trees.append(nodes)
    return {"kind": "forest", "features": features, "classes": model.classes_.tolist(),
            "trees": trees}


