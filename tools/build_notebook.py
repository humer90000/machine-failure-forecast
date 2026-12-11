#!/usr/bin/env python
"""Regenerates notebook.ipynb from the cell list below:  python tools/build_notebook.py

Handy so the notebook never drifts away from the code. You can of course also
just edit notebook.ipynb in Jupyter, it's a normal notebook.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CELLS = [
    ("md", """# Predictive Maintenance - step-by-step notebook

This notebook does exactly what `python main.py` does, but one step at a time, so you can
look at every table and chart and change things on the way.

**How to use it:** run the cells from top to bottom (`Shift + Enter`).
All settings come from `config.yaml`. To try something quickly, change a value in the
*Settings* cell below - no need to edit the file."""),

    ("code", """import os, sys
import matplotlib.pyplot as plt
import pandas as pd

# make sure Python can find the project code, whatever folder Jupyter was started in
PROJECT_ROOT = os.path.abspath(".")
if not os.path.exists(os.path.join(PROJECT_ROOT, "predmaint")):
    PROJECT_ROOT = os.path.abspath("..")
sys.path.insert(0, PROJECT_ROOT)

from predmaint.config import load_config
from predmaint.data import prepare_dataset
from predmaint.train import split_data, train_models
from predmaint.evaluate import evaluate_models, permutation_importance_table, native_importance_table
from predmaint import plots as P

pd.set_option("display.width", 160)
print("Project folder:", PROJECT_ROOT)"""),

    ("md", """## 1. Settings
Everything is read from `config.yaml`. Below you can override any value just for this notebook.
Each line is one setting - remove the `#` in front of a line to switch it on."""),

    ("code", """cfg = load_config(os.path.join(PROJECT_ROOT, "config.yaml"))

# ---- try your own values here (remove the # to activate) -------------------
# cfg["split"]["test_size"] = 0.30                          # 30% of rows for the final exam
# cfg["preprocessing"]["imbalance"] = "oversample"          # class_weight | oversample | none
# cfg["evaluation"]["decision_threshold"] = 0.3             # lower = catch more failures
# cfg["models"]["random_forest"]["params"]["n_estimators"] = 500
# cfg["models"]["knn"]["enabled"] = True                    # switch on another model
# cfg["data"]["path"] = "data/my_other_file.csv"            # use a different dataset
# -----------------------------------------------------------------------------

print("Data file     :", cfg["data"]["path"])
print("Target column :", cfg["data"]["target"])
print("Test size     :", cfg["split"]["test_size"])
print("Models        :", [m for m, b in cfg["models"].items() if b["enabled"]])"""),

    ("md", """## 2. Load and clean the data
`prepare_dataset` loads the CSV, removes duplicates and id/leakage columns, builds the 0/1 target
and returns the table of features `X`, the target `y` and a small report `info`."""),

    ("code", """X, y, info = prepare_dataset(cfg)
numeric, categorical = info["numeric_features"], info["categorical_features"]
display(X.head())
print("Failure rate:", round(y.mean() * 100, 2), "%")
print("Numeric features    :", numeric)
print("Categorical features:", categorical)"""),

    ("md", """## 3. Explore: how do the sensors relate to failures?
* **Class balance** - how rare are failures?
* **Distributions** - where blue (normal) and orange (failure) shapes differ, the sensor carries a signal.
* **Correlation** - red = move together, blue = move in opposite directions."""),

    ("code", """fig = P.plot_target_balance(y); plt.show()"""),
    ("code", """fig = P.plot_distributions(X, y, numeric); plt.show()"""),
    ("code", """fig = P.plot_boxplots(X, y, numeric); plt.show()"""),
    ("code", """fig = P.plot_correlation(X, y, numeric); plt.show()"""),

    ("md", """## 4. Split into train and test
The model learns on the **train** rows. The **test** rows stay hidden until the final exam."""),

    ("code", """X_train, X_test, y_train, y_test = split_data(X, y, cfg)
print(f"Train: {len(X_train):,} rows  (failures: {int(y_train.sum())})")
print(f"Test : {len(X_test):,} rows  (failures: {int(y_test.sum())})")"""),

    ("md", """## 5. Train the models
This is the "learning" step. Inside, for every model, it boils down to one line: `model.fit(X_train, y_train)`.
Preprocessing (filling gaps, scaling, encoding) is part of the same pipeline, learned on train rows only."""),

    ("code", """results = train_models(cfg, X_train, y_train, numeric, categorical)
print("Trained:", list(results))"""),

    ("md", """## 6. Grade them on the test set
Remember: with rare failures, **accuracy alone is misleading**. Look at recall (failures caught),
precision (alarms that were real) and F1 (the balance)."""),

    ("code", """table = evaluate_models(results, X_train, y_train, X_test, y_test, cfg)
display(table.round(3))"""),

    ("code", """fig = P.plot_metric_comparison(table); plt.show()"""),
    ("code", """fig = P.plot_confusion_matrices(results); plt.show()"""),
    ("code", """fig = P.plot_roc_pr(results, y_test); plt.show()"""),

    ("md", """## 7. Which sensors matter most?"""),

    ("code", """perm = permutation_importance_table(results, X_test, y_test, cfg)
native = native_importance_table(results, numeric, categorical)
fig = P.plot_importance_permutation(perm, cfg["evaluation"]["top_n_features"], cfg["evaluation"]["primary_metric"]); plt.show()"""),

    ("code", """if native:
    fig = P.plot_importance_native(native, cfg["evaluation"]["top_n_features"]); plt.show()"""),

    ("md", """## 8. Use a trained model on a few rows
Pick any model from `results` and ask for failure probabilities."""),

    ("code", """best = table.iloc[0]["model"]
model = results[best]["model"]
sample = X_test.head(10).copy()
sample["failure_probability"] = model.predict_proba(sample)[:, 1].round(3)
sample["failure_predicted"] = model.predict(X_test.head(10))
sample["really_failed"] = y_test.head(10).values
print("Model used:", best, "| threshold:", results[best]["threshold"])
display(sample)"""),

    ("md", """## 9. Save everything (reports, PDF, models)
Run this cell to do the full run with the settings above and write all files to `outputs/` and `models/`.
(It repeats the training - that is fine, results are the same because the random seed is fixed.)"""),

    ("code", """# from predmaint.pipeline import run
# ctx = run(cfg)      # remove the # on both lines to run the full pipeline"""),
]


def build():
    cells = []
    for kind, text in CELLS:
        base = {"metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "md":
            cells.append({"cell_type": "markdown", **base})
        else:
            cells.append({"cell_type": "code", "execution_count": None, "outputs": [], **base})
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = ROOT / "notebook.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    build()
