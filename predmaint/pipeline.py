"""The full workflow in one function, run(cfg).

load -> clean -> split -> explore -> train -> evaluate -> plot -> save -> report
main.py calls this; the notebook uses the same pieces one at a time.
"""

import json

import joblib
import numpy as np
import pandas as pd
import yaml

from . import plots as P
from .data import prepare_dataset
from .evaluate import evaluate_models, native_importance_table, permutation_importance_table
from .report import write_reports
from .train import split_data, train_models
from .utils import ensure_dir, log, resolve_path


def save_models(results, ctx):
    # each .joblib holds the model plus what predict.py needs to reuse it later
    models_dir = ensure_dir(ctx["cfg"]["output"]["models_dir"])
    for name, res in results.items():
        bundle = {
            "model": res["model"],
            "model_name": name,
            "threshold": res["threshold"],
            "config": ctx["cfg"],
            "numeric_features": ctx["info"]["numeric_features"],
            "categorical_features": ctx["info"]["categorical_features"],
            "input_columns": list(ctx["X"].columns),
        }
        joblib.dump(bundle, models_dir / f"{name}.joblib")
        if name == ctx["best"]:
            joblib.dump(bundle, models_dir / "best_model.joblib")
    info = {
        "best_model": ctx["best"],
        "models": list(results),
        "thresholds": {n: r["threshold"] for n, r in results.items()},
        "input_columns": list(ctx["X"].columns),
        "positive_label": ctx["info"]["positive_label"],
    }
    (models_dir / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(f"Saved {len(results)} models to {models_dir}")


def _jsonable(obj):
    # json can't handle numpy types out of the box
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    return str(obj)


def run(cfg):
    out_dir = ensure_dir(cfg["output"]["dir"])
    plots_dir = ensure_dir(out_dir / "plots")
    dpi = cfg["plots"]["dpi"]
    wanted = set(cfg["plots"]["include"])

    # load + clean + pick features
    X, y, info = prepare_dataset(cfg)
    numeric, categorical = info["numeric_features"], info["categorical_features"]

    X_train, X_test, y_train, y_test = split_data(X, y, cfg)
    log(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows "
        f"(failures: {int(y_train.sum())} train / {int(y_test.sum())} test)")

    saved = {}

    def draw(key, fn, *args, **kwargs):
        path = plots_dir / f"{key}.png"
        fn(*args, save_to=str(path), dpi=dpi, **kwargs)
        saved[key] = path

    # exploring the raw data (uses the full table, nothing is learned from it)
    log("Exploring the data ...")
    if "target_balance" in wanted:
        draw("target_balance", P.plot_target_balance, y)
    if numeric and "distributions" in wanted:
        draw("distributions", P.plot_distributions, X, y, numeric)
    if numeric and "boxplots" in wanted:
        draw("boxplots", P.plot_boxplots, X, y, numeric)
    if numeric and "correlation" in wanted:
        draw("correlation", P.plot_correlation, X, y, numeric)
    target_corr = None
    if numeric:
        target_corr = X[numeric].corrwith(y).dropna()
        target_corr = target_corr.reindex(target_corr.abs().sort_values(ascending=False).index)

    # train, then grade on the test part
    results = train_models(cfg, X_train, y_train, numeric, categorical)
    table = evaluate_models(results, X_train, y_train, X_test, y_test, cfg)
    best = table.iloc[0]["model"]
    log("\n" + table[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]].round(3).to_string(index=False))
    log(f"Best model by {cfg['evaluation']['primary_metric']}: {best}")

    log("Measuring feature importance ...")
    perm = permutation_importance_table(results, X_test, y_test, cfg)
    native = native_importance_table(results, numeric, categorical)

    log("Drawing result charts ...")
    if "confusion_matrices" in wanted:
        draw("confusion_matrices", P.plot_confusion_matrices, results)
        for name, res in results.items():
            draw(f"confusion_matrix_{name}", P.plot_confusion_matrix, res["metrics"], name)
    if "metric_comparison" in wanted:
        draw("metric_comparison", P.plot_metric_comparison, table)
    if "roc_pr_curves" in wanted:
        draw("roc_pr_curves", P.plot_roc_pr, results, y_test)
    if "feature_importance" in wanted:
        top_n = cfg["evaluation"]["top_n_features"]
        draw("feature_importance_permutation", P.plot_importance_permutation, perm, top_n,
             cfg["evaluation"]["primary_metric"])
        if native:
            draw("feature_importance_native", P.plot_importance_native, native, top_n)

    # importance numbers as a csv too
    imp_rows = []
    for name, df in perm.items():
        imp_rows += [dict(model=name, kind="permutation", **r._asdict()) for r in df.itertuples(index=False)]
    for name, df in native.items():
        imp_rows += [dict(model=name, kind="native", feature=r.feature, importance=r.importance, std=np.nan)
                     for r in df.itertuples(index=False)]
    pd.DataFrame(imp_rows).to_csv(out_dir / "feature_importance.csv", index=False)

    ctx = {
        "cfg": cfg, "info": info, "X": X, "y": y, "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test, "results": results, "table": table, "best": best,
        "perm": perm, "native": native, "plots": saved, "out_dir": out_dir, "target_corr": target_corr,
    }

    # models, a copy of the settings used, summary json, reports
    if cfg["output"]["save_models"]:
        save_models(results, ctx)
    with open(out_dir / "used_config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump({k: v for k, v in cfg.items()}, fh, sort_keys=False, allow_unicode=True)
    summary = {
        "best_model": best, "primary_metric": cfg["evaluation"]["primary_metric"],
        "data": info, "results": table.to_dict(orient="records"),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=_jsonable), encoding="utf-8")
    ctx["report_paths"] = write_reports(ctx)

    log(f"All done. Open the folder: {out_dir}")
    return ctx
