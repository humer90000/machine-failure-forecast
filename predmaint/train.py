"""Splitting the data and training the models.

"Training" in sklearn is really just  model.fit(X_train, y_train).  The rest of
this file is the stuff around that line: tuning, threshold, cross-validation, timing.
"""

import time
import warnings
from collections import OrderedDict

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from .models import ThresholdedClassifier, build_model
from .preprocessing import build_preprocessor
from .utils import log, warn

# our metric names -> what sklearn calls them.
# zero_division=0 so a model that never flags anything just scores 0 and doesn't spam warnings
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def split_data(X, y, cfg):
    s = cfg["split"]
    # stratify keeps the failure rate the same in train and test
    stratify = y if (s["stratify"] and s["shuffle"]) else None
    return train_test_split(
        X,
        y,
        test_size=s["test_size"],
        random_state=s["random_seed"],
        shuffle=s["shuffle"],
        stratify=stratify,
    )


def make_cv(n_folds, y, seed):
    # can't have more folds than minority rows, so shrink if the data is tiny
    minority = int(min((y == 0).sum(), (y == 1).sum()))
    n_folds = min(int(n_folds), minority)
    if n_folds < 2:
        return None
    return StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)


def _threshold_score(metric, y_true, pred):
    if metric == "accuracy":
        return accuracy_score(y_true, pred)
    fn = {"precision": precision_score, "recall": recall_score, "f1": f1_score}[metric]
    return fn(y_true, pred, zero_division=0)


def choose_threshold(clf, X, y, cv, metric):
    # scan 0.05..0.95 on out-of-fold predictions, keep whichever scores best
    if metric not in ("accuracy", "precision", "recall", "f1"):
        metric = "f1"  # the auc ones don't depend on a threshold
    proba = cross_val_predict(clone(clf), X, y, cv=cv, method="predict_proba")[:, 1]
    best_t, best_score = 0.5, -1.0
    for t in np.arange(0.05, 0.951, 0.01):
        score = _threshold_score(metric, y, (proba >= t).astype(int))
        if score > best_score:
            best_t, best_score = float(round(t, 2)), score
    return best_t


def train_models(cfg, X_train, y_train, numeric, categorical):
    """Trains every enabled model, returns {name: details}."""
    # we print one readable convergence note per model below instead of sklearn's wall of text
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    seed = cfg["split"]["random_seed"]
    n_jobs = cfg["performance"]["n_jobs"]
    tcfg, ecfg = cfg["tuning"], cfg["evaluation"]
    primary = ecfg["primary_metric"]
    results = OrderedDict()

    cv_tune = make_cv(tcfg["cv_folds"], y_train, seed)
    cv_eval = make_cv(ecfg["cv_folds"], y_train, seed)
    oversample = (
        cfg["preprocessing"]["oversample_ratio"] if cfg["preprocessing"]["imbalance"] == "oversample" else None
    )

    for name, mcfg in cfg["models"].items():
        if not mcfg["enabled"]:
            continue
        log(f"--- Training: {name}")
        estimator, notes = build_model(name, mcfg, cfg)
        for note in notes:
            warn(note)

        pipeline = Pipeline(
            [("prep", build_preprocessor(cfg, numeric, categorical)), ("model", estimator)]
        )
        clf = ThresholdedClassifier(
            pipeline=pipeline, threshold=0.5, oversample_ratio=oversample, random_state=seed
        )

        # hyper-parameter search (only if switched on)
        best_params, best_cv_score = None, None
        if tcfg["enabled"] and mcfg["tune_grid"] and cv_tune is not None:
            grid = {f"pipeline__model__{k}": v for k, v in mcfg["tune_grid"].items()}
            scoring = SCORING.get(tcfg["scoring"] or primary, "f1")
            if tcfg["method"] == "random":
                n_iter = min(int(tcfg["n_iter"]), len(ParameterGrid(grid)))
                search = RandomizedSearchCV(
                    clf, grid, n_iter=n_iter, scoring=scoring, cv=cv_tune, n_jobs=n_jobs, random_state=seed
                )
            else:
                search = GridSearchCV(clf, grid, scoring=scoring, cv=cv_tune, n_jobs=n_jobs)
            log(f"Tuning {name} ({tcfg['method']} search, {len(ParameterGrid(grid))} combinations) ...")
            search.fit(X_train, y_train)
            best_params = {k.replace("pipeline__model__", ""): v for k, v in search.best_params_.items()}
            best_cv_score = float(search.best_score_)
            clf = clone(search.best_estimator_)
            log(f"Best settings: {best_params}  (CV {tcfg['scoring'] or primary} = {best_cv_score:.3f})")
        elif tcfg["enabled"] and not mcfg["tune_grid"]:
            warn(f"{name}: tuning is on but this model has no tune_grid - using its normal params.")

        # threshold: fixed number or "auto"
        if ecfg["decision_threshold"] == "auto":
            if cv_eval is None:
                warn("Not enough minority rows to choose a threshold automatically - using 0.5.")
                threshold = 0.5
            else:
                threshold = choose_threshold(clf, X_train, y_train, cv_eval, primary)
                log(f"Automatic threshold for {name}: {threshold}")
        else:
            threshold = float(ecfg["decision_threshold"])
        clf.set_params(threshold=threshold)

        # here it is, the actual training
        started = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf.fit(X_train, y_train)
        fit_seconds = time.time() - started
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            warn(f"{name} did not fully converge. Try a bigger max_iter in its params, "
                 "or keep preprocessing.scaling = standard.")

        # cv on the train part, just to see how stable the score is
        cv_mean = cv_std = None
        if cv_eval is not None:
            scores = cross_val_score(
                clone(clf), X_train, y_train, cv=cv_eval, scoring=SCORING[primary], n_jobs=n_jobs
            )
            cv_mean, cv_std = float(scores.mean()), float(scores.std())

        results[name] = {
            "model": clf,
            "threshold": threshold,
            "fit_seconds": float(fit_seconds),
            "tuned_params": best_params,
            "tuning_cv_score": best_cv_score,
            "cv_mean": cv_mean,
            "cv_std": cv_std,
            "notes": notes,
        }
    return results
