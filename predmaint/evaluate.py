"""Scoring the trained models and working out which sensors matter."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .preprocessing import transformed_feature_names
from .train import SCORING


def compute_metrics(y_true, proba, threshold):
    y_true = np.asarray(y_true)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true, proba)) if both_classes else float("nan"),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_models(results, X_train, y_train, X_test, y_test, cfg):
    """Scores every model on the test set, stores the numbers in `results`, returns a table."""
    primary = cfg["evaluation"]["primary_metric"]
    rows = []
    for name, res in results.items():
        model = res["model"]
        proba_test = model.predict_proba(X_test)[:, 1]
        proba_train = model.predict_proba(X_train)[:, 1]
        metrics = compute_metrics(y_test, proba_test, res["threshold"])
        train_metrics = compute_metrics(y_train, proba_train, res["threshold"])
        res["test_proba"] = proba_test
        res["metrics"] = metrics

        row = {"model": name}
        row.update({k: metrics[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]})
        row.update({k: metrics[k] for k in ["tn", "fp", "fn", "tp"]})
        row["threshold"] = res["threshold"]
        row[f"train_{primary}"] = train_metrics[primary]  # next to the test score: big gap means overfitting
        row[f"cv_{primary}_mean"] = res["cv_mean"]
        row[f"cv_{primary}_std"] = res["cv_std"]
        row["fit_seconds"] = res["fit_seconds"]
        rows.append(row)

    table = pd.DataFrame(rows).sort_values(primary, ascending=False).reset_index(drop=True)
    return table


def permutation_importance_table(results, X_test, y_test, cfg):
    """Shuffle one sensor at a time and see how much the score falls.

    Bigger drop = the model leans on that sensor harder. Works with any model.
    """
    scoring = SCORING[cfg["evaluation"]["primary_metric"]]
    out = {}
    for name, res in results.items():
        pi = permutation_importance(
            res["model"],
            X_test,
            y_test,
            scoring=scoring,
            n_repeats=int(cfg["evaluation"]["permutation_repeats"]),
            random_state=cfg["split"]["random_seed"],
            n_jobs=cfg["performance"]["n_jobs"],
        )
        out[name] = (
            pd.DataFrame(
                {"feature": list(X_test.columns), "importance": pi.importances_mean, "std": pi.importances_std}
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
    return out


def native_importance_table(results, numeric, categorical):
    """The model's built-in importance (trees) or |coefficients| (linear).

    One-hot columns get summed back into the column they came from.
    Models that have neither attribute (knn, svm with rbf) are skipped.
    """
    out = {}
    for name, res in results.items():
        pipe = res["model"].pipeline_
        est = pipe.named_steps["model"]
        if hasattr(est, "feature_importances_"):
            values, kind = np.asarray(est.feature_importances_, dtype=float), "feature_importances_"
        elif hasattr(est, "coef_"):
            values, kind = np.abs(np.asarray(est.coef_, dtype=float)).ravel(), "|coefficient|"
        else:
            continue
        names, origin = transformed_feature_names(pipe.named_steps["prep"], numeric, categorical)
        if len(names) != len(values):
            continue
        df = pd.DataFrame({"feature": [origin[n] for n in names], "importance": values})
        df = df.groupby("feature", as_index=False)["importance"].sum()
        total = df["importance"].sum()
        if total > 0:
            df["importance"] = df["importance"] / total  # as a share of the total, easier to compare
        df = df.sort_values("importance", ascending=False).reset_index(drop=True)
        df.attrs["kind"] = kind
        out[name] = df
    return out
