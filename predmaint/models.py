"""Model catalogue + a small wrapper that adds a decision threshold.

Adding your own model:
  * no code: put a block with a `class:` line in config.yaml, like
        models:
          extra_trees:
            enabled: true
            class: sklearn.ensemble.ExtraTreesClassifier
            params: {n_estimators: 200}
  * or add one line to MODEL_REGISTRY below
"""

import importlib
import inspect

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .utils import warn

class SVCWithProba(SVC):
    """SVC with predict_proba but without probability=True.

    Newer sklearn versions are deprecating that flag, so we skip it. The "probability"
    is just a sigmoid of the margin distance. Not calibrated, but the ranking is right,
    which is all ROC curves and thresholds need.
    """

    def predict_proba(self, X):
        distance = self.decision_function(X)
        p = 1.0 / (1.0 + np.exp(-distance))
        return np.column_stack([1.0 - p, p])


# name in config.yaml -> sklearn class
MODEL_REGISTRY = {
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "svm": SVCWithProba,
    "knn": KNeighborsClassifier,
}

# optional extras, only picked up if they happen to be installed
try:
    from xgboost import XGBClassifier

    MODEL_REGISTRY["xgboost"] = XGBClassifier
except Exception:
    pass
try:
    from lightgbm import LGBMClassifier

    MODEL_REGISTRY["lightgbm"] = LGBMClassifier
except Exception:
    pass


def resolve_class(name, model_cfg):
    dotted = model_cfg.get("class")
    if dotted:
        module_name, _, class_name = dotted.rpartition(".")
        try:
            return getattr(importlib.import_module(module_name), class_name)
        except Exception as exc:
            raise ValueError(f"Could not import '{dotted}' for model '{name}': {exc}")
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Built-in models: {sorted(MODEL_REGISTRY)}. "
            "To use another one, add a 'class: package.module.ClassName' line to its config block."
        )
    return MODEL_REGISTRY[name]


def build_model(name, model_cfg, cfg):
    """Returns (estimator, notes). Notes are little remarks we print as warnings."""
    cls = resolve_class(name, model_cfg)
    params = dict(model_cfg.get("params") or {})
    accepted = set(inspect.signature(cls.__init__).parameters)
    notes = []

    # one seed everywhere so runs are repeatable
    if "random_state" in accepted and "random_state" not in params:
        params["random_state"] = cfg["split"]["random_seed"]

    if cfg["preprocessing"]["imbalance"] == "class_weight":
        if "class_weight" in accepted:
            params.setdefault("class_weight", "balanced")
        else:
            notes.append(f"{name} has no class_weight option, so imbalance is not handled for it.")

    # catch typos in param names here, sklearn's own error is much harder to read
    unknown = [k for k in params if k not in accepted and "kwargs" not in accepted]
    if unknown:
        raise ValueError(
            f"Model '{name}' does not have the setting(s) {unknown}. "
            f"Settings it understands: {sorted(a for a in accepted if a not in ('self', 'kwargs'))}"
        )
    try:
        return cls(**params), notes
    except TypeError as exc:
        raise ValueError(f"Could not create model '{name}' with params {params}: {exc}")


def random_oversample(X, y, ratio, seed):
    # duplicate random minority rows until minority/majority hits `ratio` (1.0 = equal)
    y = np.asarray(y)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return X, y
    minority, majority = (pos_idx, neg_idx) if len(pos_idx) < len(neg_idx) else (neg_idx, pos_idx)
    target_size = int(len(majority) * ratio)
    if target_size <= len(minority):
        return X, y
    rng = np.random.RandomState(seed)
    extra = rng.choice(minority, size=target_size - len(minority), replace=True)
    all_idx = np.concatenate([np.arange(len(y)), extra])
    return X.iloc[all_idx], y[all_idx]


class ThresholdedClassifier(ClassifierMixin, BaseEstimator):
    """Pipeline (preprocessing + model) with two extras bolted on.

    threshold:        flag a row when P(failure) >= threshold. Lower = catch more, more false alarms.
    oversample_ratio: duplicate minority rows, but only inside fit(), so it only ever touches
                      the training part. That also keeps cross-validation honest.
    """

    def __init__(self, pipeline=None, threshold=0.5, oversample_ratio=None, random_state=42):
        self.pipeline = pipeline
        self.threshold = threshold
        self.oversample_ratio = oversample_ratio
        self.random_state = random_state

    def fit(self, X, y):
        X_fit, y_fit = X, np.asarray(y)
        if self.oversample_ratio:
            X_fit, y_fit = random_oversample(X, y, self.oversample_ratio, self.random_state)
        self.pipeline_ = clone(self.pipeline).fit(X_fit, y_fit)
        self.classes_ = self.pipeline_.classes_
        return self

    def predict_proba(self, X):
        return self.pipeline_.predict_proba(X)

    def predict(self, X):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= self.threshold).astype(int)
