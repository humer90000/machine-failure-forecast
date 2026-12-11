"""Loading and checking the config.

Who wins when settings clash (last one wins):
    built-in defaults  ->  config.yaml  ->  command line (--set, --data, ...)
"""

import copy
from pathlib import Path

import yaml

from .utils import resolve_path


class ConfigError(Exception):
    pass


# fallback values. config.yaml has the long explanation for every one of them
DEFAULTS = {
    "project": {"name": "Predictive Maintenance", "description": "", "data_note": ""},
    "data": {
        "path": None,
        "download_url": None,
        "separator": ",",
        "target": None,
        "positive_label": 1,
        "id_columns": [],
        "leakage_columns": [],
        "drop_duplicates": True,
        "sample_rows": None,
    },
    "features": {
        "auto_detect": True,
        "numeric": [],
        "categorical": [],
        "max_categories": 20,
        "engineered": {},
    },
    "preprocessing": {
        "missing_values": "median",
        "outliers": "none",
        "iqr_factor": 1.5,
        "zscore_limit": 3.0,
        "scaling": "standard",
        "imbalance": "class_weight",
        "oversample_ratio": 1.0,
    },
    "split": {"test_size": 0.2, "stratify": True, "shuffle": True, "random_seed": 42},
    "models": {
        "logistic_regression": {
            "enabled": True,
            "params": {"max_iter": 1000},
            "tune_grid": {"C": [0.01, 0.1, 1, 10, 100]},
        },
        "decision_tree": {
            "enabled": True,
            "params": {"max_depth": 6},
            "tune_grid": {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 5, 20]},
        },
        "random_forest": {
            "enabled": True,
            "params": {"n_estimators": 300},
            "tune_grid": {"max_depth": [None, 8, 16], "min_samples_leaf": [1, 3, 5]},
        },
    },
    "tuning": {"enabled": False, "method": "grid", "n_iter": 20, "cv_folds": 5, "scoring": None},
    "evaluation": {
        "primary_metric": "f1",
        "decision_threshold": 0.5,
        "cv_folds": 5,
        "permutation_repeats": 10,
        "top_n_features": 10,
    },
    "performance": {"n_jobs": -1},
    "plots": {
        "include": [
            "target_balance",
            "distributions",
            "boxplots",
            "correlation",
            "confusion_matrices",
            "metric_comparison",
            "roc_pr_curves",
            "feature_importance",
        ],
        "dpi": 150,
    },
    "output": {
        "dir": "outputs",
        "models_dir": "models",
        "save_models": True,
        "generate_pdf": True,
        "report_title": "Predictive Maintenance - Model Comparison Report",
        "author": "",
    },
}

CHOICES = {
    ("preprocessing", "missing_values"): ["median", "mean", "most_frequent", "drop"],
    ("preprocessing", "outliers"): ["none", "iqr", "zscore"],
    ("preprocessing", "scaling"): ["standard", "minmax", "robust", "none"],
    ("preprocessing", "imbalance"): ["class_weight", "oversample", "none"],
    ("tuning", "method"): ["grid", "random"],
    ("evaluation", "primary_metric"): ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"],
}

PLOT_NAMES = DEFAULTS["plots"]["include"]


def deep_merge(base, extra):
    # dicts get merged, everything else is just replaced.
    # exception: a "models:" block replaces the default one completely,
    # otherwise a model you left out would quietly stay switched on
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if key == "models" and isinstance(value, dict):
            out[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_override(cfg, dotted_key, value):
    # "split.test_size" -> cfg["split"]["test_size"] = value
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise ConfigError(f"Cannot set '{dotted_key}': '{k}' is not a section.")
    node[keys[-1]] = value


def parse_override_strings(items):
    # ['split.test_size=0.3', 'tuning.enabled=true'] -> {'split.test_size': 0.3, ...}
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ConfigError(f"Bad --set value '{item}'. Use the form  section.key=value")
        key, raw = item.split("=", 1)
        out[key.strip()] = yaml.safe_load(raw)  # yaml figures out 0.3 / true / null / [1,2]
    return out


def load_config(path=None, overrides=None):
    user_cfg = {}
    if path and str(path).lower() != "none":
        p = resolve_path(path)
        if not p.exists():
            raise ConfigError(f"Config file not found: {p}")
        with open(p, "r", encoding="utf-8") as fh:
            user_cfg = yaml.safe_load(fh) or {}

    cfg = deep_merge(DEFAULTS, user_cfg)
    for key, value in (overrides or {}).items():
        apply_override(cfg, key, value)

    _normalize_models(cfg)
    validate_config(cfg)
    return cfg


def _normalize_models(cfg):
    # fill in enabled / params / tune_grid when a model block skips them
    fixed = {}
    for name, block in (cfg.get("models") or {}).items():
        block = block or {}
        fixed[name] = {
            "enabled": bool(block.get("enabled", True)),
            "params": block.get("params") or {},
            "tune_grid": block.get("tune_grid") or {},
        }
        if "class" in block:
            fixed[name]["class"] = block["class"]
    cfg["models"] = fixed


def validate_config(cfg):
    # fail early with a readable message instead of blowing up halfway through training
    if not cfg["data"]["path"]:
        raise ConfigError("data.path is empty. Tell me where your CSV file is (data.path).")
    if not cfg["data"]["target"]:
        raise ConfigError("data.target is empty. Tell me which column to predict (data.target).")

    for (section, key), allowed in CHOICES.items():
        value = cfg[section][key]
        if value not in allowed:
            raise ConfigError(f"{section}.{key} = '{value}' is not valid. Choose one of: {allowed}")

    ts = cfg["split"]["test_size"]
    if not (isinstance(ts, (int, float)) and 0 < ts < 1):
        raise ConfigError("split.test_size must be a number between 0 and 1 (for example 0.2 = 20%).")

    thr = cfg["evaluation"]["decision_threshold"]
    if thr != "auto" and not (isinstance(thr, (int, float)) and 0 < thr < 1):
        raise ConfigError("evaluation.decision_threshold must be a number between 0 and 1, or 'auto'.")

    if not any(m["enabled"] for m in cfg["models"].values()):
        raise ConfigError("No model is enabled. Set 'enabled: true' for at least one model.")

    bad = [p for p in cfg["plots"]["include"] if p not in PLOT_NAMES]
    if bad:
        raise ConfigError(f"Unknown plot name(s): {bad}. Available: {PLOT_NAMES}")
