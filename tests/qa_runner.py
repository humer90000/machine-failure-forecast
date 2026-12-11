#!/usr/bin/env python
"""Smoke / scenario tests. Runs main.py and predict.py a hundred different ways.

  python tests/qa_runner.py             everything (takes ~10 min)
  python tests/qa_runner.py happy       only groups starting with "happy"
  python tests/qa_runner.py extra       only the multi-step checks at the end
  python tests/qa_runner.py --list

A scenario fails if the exit code / output / files aren't what we expect, or if
the user would ever see a raw python traceback.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.make_demo_data import make  # noqa: E402

WORK = Path(tempfile.gettempdir()) / "predmaint_qa"
DATA = WORK / "data"
PY = sys.executable

TARGET = "Machine failure"
LEAK = '["TWF","HDF","PWF","OSF","RNF"]'
IDS = '["UDI","Product ID"]'
FAST = [
    "--set", "models.random_forest.params.n_estimators=40",
    "--set", "evaluation.cv_folds=3",
    "--set", "evaluation.permutation_repeats=3",
]
NOAUTO = ["--config", "none", "--target", TARGET, "--set", f"data.id_columns={IDS}",
          "--set", f"data.leakage_columns={LEAK}"]


# fake data variants: nans, text labels, duplicates, other separators etc.
def build_data():
    DATA.mkdir(parents=True, exist_ok=True)
    base = make(10000, seed=7)
    base.to_csv(DATA / "base.csv", index=False)
    base.head(800).to_csv(DATA / "small.csv", index=False)
    rng = np.random.RandomState(1)

    nan = base.copy()
    for c in ["Air temperature [K]", "Torque [Nm]", "Tool wear [min]", "Rotational speed [rpm]"]:
        nan.loc[rng.rand(len(nan)) < 0.05, c] = np.nan
    nan.loc[rng.rand(len(nan)) < 0.03, "Type"] = np.nan
    nan.loc[rng.choice(len(nan), 20, replace=False), TARGET] = np.nan
    nan.to_csv(DATA / "nan.csv", index=False)

    txt = base.copy()
    txt[TARGET] = np.where(txt[TARGET] == 1, "Fail", "OK")
    txt.to_csv(DATA / "text_target.csv", index=False)

    base.to_csv(DATA / "semicolon.csv", index=False, sep=";")
    pd.concat([base, base.head(500)]).to_csv(DATA / "dups.csv", index=False)

    garbage = base.copy()
    garbage["Torque [Nm]"] = garbage["Torque [Nm]"].astype(object)
    garbage.loc[rng.rand(len(garbage)) < 0.02, "Torque [Nm]"] = "abc"
    garbage.to_csv(DATA / "garbage.csv", index=False)

    extra = base.copy()
    extra["const_col"] = 5
    extra["serial_text"] = [f"SN-{i}" for i in range(len(extra))]
    extra.to_csv(DATA / "const_highcard.csv", index=False)

    base.drop(columns=["Type"]).to_csv(DATA / "no_cat.csv", index=False)

    cyr = base.rename(columns={"Air temperature [K]": "Температура воздуха", "Torque [Nm]": "Крутящий момент",
                               TARGET: "Отказ"})
    cyr.to_csv(DATA / "cyrillic.csv", index=False, encoding="utf-8")

    tiny = pd.concat([base[base[TARGET] == 0].head(57), base[base[TARGET] == 1].head(3)])
    tiny.to_csv(DATA / "tiny.csv", index=False)

    one = base.copy()
    one[TARGET] = 0
    one.to_csv(DATA / "one_class.csv", index=False)

    leak = base.copy()
    leak["answer_copy"] = leak[TARGET]
    leak.to_csv(DATA / "leak.csv", index=False)

    wide = base.copy()
    for i in range(30):
        wide[f"extra_sensor_{i}"] = rng.normal(size=len(wide))
    wide.to_csv(DATA / "wide.csv", index=False)

    base.head(20).drop(columns=[TARGET]).to_csv(DATA / "new_readings.csv", index=False)
    base.head(20).drop(columns=[TARGET, "Torque [Nm]"]).to_csv(DATA / "new_missing_col.csv", index=False)
    (DATA / "empty.csv").write_text("", encoding="utf-8")
    (DATA / "header_only.csv").write_text(",".join(base.columns) + "\n", encoding="utf-8")


# scenario = (group, name, args, expectations)
# expectations: rc (default 0), has / not_has (text in the output), files / no_files (in the output dir)
def d(name):
    return str(DATA / name)


FULL_FILES = ["report.pdf", "model_comparison.csv", "model_comparison.md", "run_summary.json",
              "feature_importance.csv", "used_config.yaml"]

S = []


def add(group, name, args, **expect):
    S.append({"group": group, "name": name, "args": args, "expect": expect})


# normal use
add("happy", "default config.yaml on AI4I-like data", ["--data", d("base.csv")] + FAST, files=FULL_FILES, has=["Best model by f1"])
add("happy", "zero-config auto-detect", ["--data", d("base.csv"), "--target", TARGET, "--config", "none",
    "--set", f"data.id_columns={IDS}", "--set", f"data.leakage_columns={LEAK}"] + FAST, files=FULL_FILES, has=["Detecting column types"])
add("happy", "test_size 0.3", ["--data", d("small.csv"), "--test-size", "0.3"] + FAST, has=["Test: 240 rows"])
add("happy", "test_size 0.5", ["--data", d("small.csv"), "--test-size", "0.5"] + FAST, has=["Test: 400 rows"])
add("happy", "shuffle false (time-series style)", ["--data", d("small.csv"), "--set", "split.shuffle=false"] + FAST, files=["report.pdf"])
add("happy", "stratify false", ["--data", d("small.csv"), "--set", "split.stratify=false"] + FAST, files=["report.pdf"])
add("happy", "different seed", ["--data", d("small.csv"), "--set", "split.random_seed=123"] + FAST, files=["report.pdf"])
add("happy", "sample_rows 500", ["--data", d("base.csv"), "--set", "data.sample_rows=500"] + FAST, has=["random sample of 500"])
add("happy", "positive text label (Fail/OK)", ["--data", d("text_target.csv"), "--positive-label", "Fail"] + FAST, files=["report.pdf"])
add("happy", "semicolon separator", ["--data", d("semicolon.csv"), "--set", "data.separator=;"] + FAST, files=["report.pdf"])
add("happy", "duplicates removed", ["--data", d("dups.csv")] + FAST, has=["Removed 500 duplicate rows"])
add("happy", "duplicates kept", ["--data", d("dups.csv"), "--set", "data.drop_duplicates=false"] + FAST, not_has=["duplicate rows."])
add("happy", "cyrillic column names", ["--data", d("cyrillic.csv"), "--config", "none", "--target", "Отказ",
    "--set", f"data.id_columns={IDS}", "--set", f"data.leakage_columns={LEAK}"] + FAST, files=["report.pdf"])
add("happy", "no categorical column", ["--data", d("no_cat.csv"), "--set", "features.categorical=[]"] + FAST, files=["report.pdf"])
add("happy", "only categorical features", ["--data", d("small.csv"), "--set", "features.numeric=[]"] + FAST, files=["model_comparison.csv"])
add("happy", "single model only", ["--data", d("small.csv"), "--set", "models.decision_tree.enabled=false",
    "--set", "models.random_forest.enabled=false"] + FAST, files=["report.pdf"])
add("happy", "wide dataset (36 features)", ["--data", d("wide.csv"), "--config", "none", "--target", TARGET,
    "--set", f"data.id_columns={IDS}", "--set", f"data.leakage_columns={LEAK}"] + FAST, files=["report.pdf"])
add("happy", "constant + high-cardinality text columns", ["--data", d("const_highcard.csv"), "--config", "none", "--target", TARGET,
    "--set", f"data.id_columns={IDS}", "--set", f"data.leakage_columns={LEAK}"] + FAST,
    has=["single value", "skipped"], files=["report.pdf"])
add("happy", "tiny dataset (60 rows, 3 failures)", ["--data", d("tiny.csv"), "--set", "evaluation.cv_folds=5"] + FAST[:2], files=["model_comparison.csv"], has=["Very little data"])
add("happy", "cv_folds = 0", ["--data", d("small.csv"), "--set", "evaluation.cv_folds=0"] + FAST[:2], files=["report.pdf"])
add("happy", "cv_folds = 1", ["--data", d("small.csv"), "--set", "evaluation.cv_folds=1"] + FAST[:2], files=["report.pdf"])

# preprocessing options
for m in ["median", "mean", "most_frequent", "drop"]:
    add("prep", f"missing_values={m} (NaNs in data)", ["--data", d("nan.csv"), "--set", f"preprocessing.missing_values={m}"] + FAST,
        files=["report.pdf"], has=["Dropping 20 rows with an empty target"])
for m in ["iqr", "zscore"]:
    add("prep", f"outliers={m}", ["--data", d("small.csv"), "--set", f"preprocessing.outliers={m}"] + FAST, files=["report.pdf"])
for m in ["minmax", "robust", "none"]:
    add("prep", f"scaling={m}", ["--data", d("small.csv"), "--set", f"preprocessing.scaling={m}"] + FAST, files=["report.pdf"])
for m in ["oversample", "none"]:
    add("prep", f"imbalance={m}", ["--data", d("small.csv"), "--set", f"preprocessing.imbalance={m}"] + FAST, files=["report.pdf"])
add("prep", "oversample ratio 0.5", ["--data", d("small.csv"), "--set", "preprocessing.imbalance=oversample",
    "--set", "preprocessing.oversample_ratio=0.5"] + FAST, files=["report.pdf"])
add("prep", "garbage text inside numeric column", ["--data", d("garbage.csv")] + FAST, has=["were not numbers"], files=["report.pdf"])
add("prep", "engineered features (3 formulas)", ["--data", d("small.csv"), "--set",
    'features.engineered={"temp_diff":"`Process temperature [K]` - `Air temperature [K]`","power_w":"`Torque [Nm]` * `Rotational speed [rpm]` * 2 * 3.14159 / 60"}'] + FAST,
    files=["report.pdf"])
add("prep", "leakage copy of target is flagged", ["--data", d("leak.csv"), "--config", "none", "--target", TARGET,
    "--set", f"data.id_columns={IDS}", "--set", f"data.leakage_columns={LEAK}"] + FAST, has=["almost perfectly correlated"])

# metrics and thresholds
for m in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
    add("eval", f"primary_metric={m}", ["--data", d("small.csv"), "--set", f"evaluation.primary_metric={m}"] + FAST,
        files=["report.pdf"], has=[f"Best model by {m}"])
add("eval", "threshold 0.3", ["--data", d("small.csv"), "--set", "evaluation.decision_threshold=0.3"] + FAST, files=["report.pdf"])
add("eval", "threshold auto (f1)", ["--data", d("small.csv"), "--set", "evaluation.decision_threshold=auto"] + FAST, has=["Automatic threshold"])
add("eval", "threshold auto + recall metric", ["--data", d("small.csv"), "--set", "evaluation.decision_threshold=auto",
    "--set", "evaluation.primary_metric=recall"] + FAST, has=["Automatic threshold"])
add("eval", "threshold auto + roc_auc metric", ["--data", d("small.csv"), "--set", "evaluation.decision_threshold=auto",
    "--set", "evaluation.primary_metric=roc_auc"] + FAST, has=["Automatic threshold"])

# models + tuning
for m in ["gradient_boosting", "svm", "knn"]:
    add("models", f"optional model {m}", ["--data", d("small.csv"), "--set", f"models.{m}.enabled=true"] + FAST, files=["report.pdf"],
        has=[f"Training: {m}"])
add("models", "custom class via dotted path (ExtraTrees)", ["--data", d("small.csv"), "--set",
    'models={"extra_trees":{"enabled":true,"class":"sklearn.ensemble.ExtraTreesClassifier","params":{"n_estimators":50}}}'] + FAST,
    files=["report.pdf"], has=["Training: extra_trees"])
add("models", "tuning grid search", ["--data", d("small.csv"), "--tune", "--set", "tuning.cv_folds=3",
    "--set", 'models.random_forest.tune_grid={"max_depth":[4,8]}'] + FAST, has=["Best settings"], files=["report.pdf"])
add("models", "tuning random search", ["--data", d("small.csv"), "--tune", "--set", "tuning.method=random", "--set", "tuning.n_iter=3",
    "--set", "tuning.cv_folds=3"] + FAST, has=["random search"])
add("models", "tuning scoring=recall", ["--data", d("small.csv"), "--tune", "--set", "tuning.scoring=recall",
    "--set", "tuning.cv_folds=3"] + FAST, has=["CV recall"])
add("models", "tuning + auto threshold + oversample together", ["--data", d("small.csv"), "--tune", "--set", "tuning.cv_folds=3",
    "--set", "evaluation.decision_threshold=auto", "--set", "preprocessing.imbalance=oversample"] + FAST, files=["report.pdf"])

# output switches
add("output", "no plots at all (plots.include=[])", ["--data", d("small.csv"), "--set", "plots.include=[]"] + FAST, files=["report.pdf"])
add("output", "only confusion matrices", ["--data", d("small.csv"), "--set", "plots.include=[confusion_matrices]"] + FAST, files=["report.pdf"])
add("output", "no pdf", ["--data", d("small.csv"), "--no-pdf"] + FAST, files=["model_comparison.csv"], no_files=["report.pdf"])
add("output", "no saved models", ["--data", d("small.csv"), "--set", "output.save_models=false"] + FAST, no_models=True)
add("output", "author + title + data note", ["--data", d("small.csv"), "--set", 'output.author="QA Team"',
    "--set", 'output.report_title="My <b>Title</b> & more"', "--set", 'project.data_note="a < b & c"'] + FAST, files=["report.pdf"])
add("output", "dpi 72", ["--data", d("small.csv"), "--set", "plots.dpi=72"] + FAST, files=["report.pdf"])

# things that must fail politely (exit 1, no traceback)
add("neg", "data file missing, no download url", ["--data", str(DATA / "nope.csv"), "--set", "data.download_url=null"] + FAST,
    rc=1, has=["Data file not found"])
add("neg", "download blocked -> friendly", ["--data", str(DATA / "nope2.csv")] + FAST, rc=1, has=["Could not download"])
add("neg", "wrong target name", ["--data", d("small.csv"), "--target", "Nope"] + FAST, rc=1, has=["not found", "Columns available"])
add("neg", "feature column typo", ["--data", d("small.csv"), "--set", 'features.numeric=["Torque [Nm]","Tool wear [mn]"]'] + FAST,
    rc=1, has=["were not found"])
add("neg", "invalid scaling value", ["--data", d("small.csv"), "--set", "preprocessing.scaling=zzz"] + FAST, rc=1, has=["Choose one of"])
add("neg", "invalid missing_values", ["--data", d("small.csv"), "--set", "preprocessing.missing_values=zzz"] + FAST, rc=1, has=["Choose one of"])
add("neg", "invalid primary metric", ["--data", d("small.csv"), "--set", "evaluation.primary_metric=zzz"] + FAST, rc=1, has=["Choose one of"])
add("neg", "test_size 1.5", ["--data", d("small.csv"), "--test-size", "1.5"] + FAST, rc=1, has=["between 0 and 1"])
add("neg", "test_size 0", ["--data", d("small.csv"), "--test-size", "0"] + FAST, rc=1, has=["between 0 and 1"])
add("neg", "test_size as text", ["--data", d("small.csv"), "--set", "split.test_size=abc"] + FAST, rc=1, has=["between 0 and 1"])
add("neg", "threshold 2", ["--data", d("small.csv"), "--set", "evaluation.decision_threshold=2"] + FAST, rc=1, has=["between 0 and 1"])
add("neg", "unknown model name", ["--data", d("small.csv"), "--set", 'models={"magic_forest":{"enabled":true}}'] + FAST, rc=1, has=["Unknown model"])
add("neg", "bad class path", ["--data", d("small.csv"), "--set",
    'models={"x":{"enabled":true,"class":"sklearn.nope.Nothing"}}'] + FAST, rc=1, has=["Could not import"])
add("neg", "all models disabled", ["--data", d("small.csv"), "--set", "models.logistic_regression.enabled=false",
    "--set", "models.decision_tree.enabled=false", "--set", "models.random_forest.enabled=false"] + FAST, rc=1, has=["No model is enabled"])
add("neg", "unknown plot name", ["--data", d("small.csv"), "--set", "plots.include=[pie_chart]"] + FAST, rc=1, has=["Unknown plot"])
add("neg", "malformed --set", ["--data", d("small.csv"), "--set", "oops"] + FAST, rc=1, has=["Bad --set"])
add("neg", "config file missing", ["--config", str(WORK / "no_such.yaml")] + FAST, rc=1, has=["Config file not found"])
add("neg", "positive_label not in data", ["--data", d("small.csv"), "--positive-label", "7"] + FAST, rc=1, has=["No row has target"])
add("neg", "only one class in data", ["--data", d("one_class.csv")] + FAST, rc=1, has=["No row has target"])
add("neg", "bad engineered formula", ["--data", d("small.csv"), "--set", 'features.engineered={"bad":"Torque + 1"}'] + FAST, rc=1,
    has=["Could not compute engineered feature"])
add("neg", "empty csv file", ["--data", d("empty.csv"), "--set", "data.download_url=null"] + FAST, rc=1)
add("neg", "csv with header only", ["--data", d("header_only.csv")] + FAST, rc=1)
add("neg", "wrong separator (all in one column)", ["--data", d("semicolon.csv")] + FAST, rc=1)
add("neg", "invalid model param value", ["--data", d("small.csv"), "--set", "models.random_forest.params.n_estimators=abc"] + FAST[2:], rc=1)
add("neg", "unknown model param name", ["--data", d("small.csv"), "--set", "models.random_forest.params.nonsense=3"] + FAST[2:], rc=1)
add("neg", "tune grid with wrong param name", ["--data", d("small.csv"), "--tune", "--set", "tuning.cv_folds=3",
    "--set", 'models.random_forest.tune_grid={"max_dept":[3,4]}'] + FAST, rc=1)
add("neg", "sample_rows far too small", ["--data", d("base.csv"), "--set", "data.sample_rows=5"] + FAST, rc=1)
add("neg", "text positive label on numeric target", ["--data", d("small.csv"), "--positive-label", "yes"] + FAST, rc=1, has=["numeric but positive_label"])
add("neg", "no usable features left", ["--data", d("small.csv"), "--set", "features.numeric=[]", "--set", "features.categorical=[]",
    "--set", "features.auto_detect=false", "--set", f"data.id_columns={IDS}"] + FAST, rc=None)


def run_one(i, sc):
    out = WORK / "runs" / f"{i:03d}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cmd = [PY, str(ROOT / "main.py"), "--output", str(out / "o"), "--set", f"output.models_dir={out / 'm'}"] + sc["args"]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=170)
    dt = time.time() - t0
    text = (p.stdout or "") + (p.stderr or "")
    e = sc["expect"]
    problems, notes = [], []

    want_rc = e.get("rc", 0)
    if want_rc is not None and p.returncode != want_rc:
        problems.append(f"exit code {p.returncode}, expected {want_rc}")
    if want_rc is None and p.returncode == 0:
        notes.append("exited 0 (accepted)")
    if "Traceback" in text:
        problems.append("Python traceback shown to the user")
    for s in e.get("has", []):
        if s not in text:
            problems.append(f"missing text: {s!r}")
    for s in e.get("not_has", []):
        if s in text:
            problems.append(f"unexpected text: {s!r}")
    for f in e.get("files", []):
        if not (out / "o" / f).exists():
            problems.append(f"file not created: {f}")
    for f in e.get("no_files", []):
        if (out / "o" / f).exists():
            problems.append(f"file should NOT exist: {f}")
    if e.get("no_models") and (out / "m").exists() and any((out / "m").iterdir()):
        problems.append("models were saved but save_models=false")
    warns = sorted({ln.strip()[:110] for ln in text.splitlines() if "Warning" in ln and "[WARN]" not in ln})
    if warns:
        notes.append(f"python warnings: {len(warns)} e.g. {warns[0]}")
    if p.returncode != 0 and "[ERROR]" in text:
        notes.append("msg: " + text.split("[ERROR]")[1].strip().splitlines()[0][:100])
    return {"ok": not problems, "problems": problems, "notes": notes, "secs": dt, "text": text}


def extra_checks():
    # checks that need several commands in a row (determinism, predict.py, sanity of the numbers)
    results = []

    def check(name, ok, detail=""):
        results.append((name, ok, detail))

    env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    base = ["--data", d("base.csv"), "--output", str(WORK / "x1"), "--set", f"output.models_dir={WORK / 'x1m'}"] + FAST

    # same seed twice should give the exact same table
    for tag in ("a", "b"):
        subprocess.run([PY, str(ROOT / "main.py"), "--data", d("small.csv"), "--output", str(WORK / f"det_{tag}"),
                        "--set", f"output.models_dir={WORK / ('detm_' + tag)}", "--no-pdf"] + FAST, capture_output=True, cwd=str(ROOT), env=env)
    a = pd.read_csv(WORK / "det_a" / "model_comparison.csv").drop(columns=["fit_seconds"])
    b = pd.read_csv(WORK / "det_b" / "model_comparison.csv").drop(columns=["fit_seconds"])
    check("determinism: same seed -> identical results", a.equals(b))

    # and another seed should change something
    subprocess.run([PY, str(ROOT / "main.py"), "--data", d("small.csv"), "--output", str(WORK / "det_c"), "--set", "split.random_seed=5",
                    "--set", f"output.models_dir={WORK / 'detm_c'}", "--no-pdf"] + FAST, capture_output=True, cwd=str(ROOT), env=env)
    c = pd.read_csv(WORK / "det_c" / "model_comparison.csv").drop(columns=["fit_seconds"])
    check("different seed -> different numbers", not a.equals(c))

    # launching from some other folder must still work
    other = WORK / "elsewhere"
    other.mkdir(exist_ok=True)
    p = subprocess.run([PY, str(ROOT / "main.py"), "--data", d("small.csv"), "--output", str(WORK / "cwd_out"), "--no-pdf",
                        "--set", f"output.models_dir={WORK / 'cwd_m'}"] + FAST, capture_output=True, text=True, cwd=str(other), env=env)
    check("run from a different working directory", p.returncode == 0 and (WORK / "cwd_out" / "model_comparison.csv").exists(), p.stderr[-200:])

    # relative paths are meant to start at the project folder, not at the cwd
    p = subprocess.run([PY, str(ROOT / "main.py"), "--data", "data/demo_ai4i_like.csv", "--no-pdf", "--output", "outputs_qa_tmp",
                        "--set", "output.models_dir=models_qa_tmp", "--set", "data.sample_rows=800"] + FAST, capture_output=True, text=True,
                       cwd=str(other), env=env)
    ok = p.returncode == 0 and (ROOT / "outputs_qa_tmp" / "model_comparison.csv").exists()
    check("relative paths resolve from the project folder", ok, p.stderr[-200:])
    shutil.rmtree(ROOT / "outputs_qa_tmp", ignore_errors=True)
    shutil.rmtree(ROOT / "models_qa_tmp", ignore_errors=True)

    # basic sanity of the numbers
    t = pd.read_csv(WORK / "det_a" / "model_comparison.csv")
    inside = t[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]].apply(lambda s: s.between(0, 1)).all().all()
    check("all metrics are inside [0, 1]", bool(inside))
    check("every model beats random guessing (ROC AUC > 0.6)", bool((t["roc_auc"] > 0.6).all()), str(t[["model", "roc_auc"]].values.tolist()))
    check("confusion counts add up to test size", bool(((t.tn + t.fp + t.fn + t.tp) == 160).all()), str((t.tn + t.fp + t.fn + t.tp).tolist()))
    f1 = 2 * t.precision * t.recall / (t.precision + t.recall).replace(0, np.nan)
    check("F1 equals 2PR/(P+R)", bool(np.allclose(f1.fillna(0), t.f1, atol=1e-9)))

    # keeping the failure-type columns as features should make the scores look way too good
    subprocess.run([PY, str(ROOT / "main.py"), "--data", d("small.csv"), "--output", str(WORK / "leak_on"), "--no-pdf",
                    "--set", "data.leakage_columns=[]", "--set", 'features.numeric=["Air temperature [K]","Torque [Nm]","TWF","HDF","PWF","OSF","RNF"]',
                    "--set", f"output.models_dir={WORK / 'leak_m'}"] + FAST, capture_output=True, cwd=str(ROOT), env=env)
    leak_t = pd.read_csv(WORK / "leak_on" / "model_comparison.csv")
    check("leakage columns inflate F1 (guard is worth it)", bool(leak_t.f1.max() > 0.95), f"max F1 with leakage = {leak_t.f1.max():.3f}")

    # predict.py round trip
    subprocess.run([PY, str(ROOT / "main.py"), "--data", d("base.csv"), "--output", str(WORK / "pr_o"), "--no-pdf",
                    "--set", f"output.models_dir={WORK / 'pr_m'}"] + FAST, capture_output=True, cwd=str(ROOT), env=env)
    pm = WORK / "pr_m" / "best_model.joblib"
    p = subprocess.run([PY, str(ROOT / "predict.py"), "--data", d("new_readings.csv"), "--model", str(pm), "--output", str(WORK / "pred.csv")],
                       capture_output=True, text=True, cwd=str(ROOT), env=env)
    ok = p.returncode == 0 and (WORK / "pred.csv").exists()
    if ok:
        pr = pd.read_csv(WORK / "pred.csv")
        ok = len(pr) == 20 and {"failure_probability", "failure_predicted"} <= set(pr.columns) and pr.failure_probability.between(0, 1).all()
    check("predict.py scores new data", ok, p.stdout[-200:] + p.stderr[-200:])
    p = subprocess.run([PY, str(ROOT / "predict.py"), "--data", d("new_readings.csv"), "--model", str(pm), "--threshold", "0.01",
                        "--output", str(WORK / "pred2.csv")], capture_output=True, text=True, cwd=str(ROOT), env=env)
    pr2 = pd.read_csv(WORK / "pred2.csv")
    check("predict.py --threshold changes the flags", pr2.failure_predicted.sum() >= pr.failure_predicted.sum() and pr2.failure_predicted.sum() > 0)
    p = subprocess.run([PY, str(ROOT / "predict.py"), "--data", d("new_missing_col.csv"), "--model", str(pm), "--output", str(WORK / "pred3.csv")],
                       capture_output=True, text=True, cwd=str(ROOT), env=env)
    check("predict.py: missing column -> friendly error", p.returncode == 1 and "missing" in p.stderr and "Traceback" not in p.stderr, p.stderr[-200:])
    p = subprocess.run([PY, str(ROOT / "predict.py"), "--data", d("new_readings.csv"), "--model", str(WORK / "nope.joblib")],
                       capture_output=True, text=True, cwd=str(ROOT), env=env)
    check("predict.py: missing model file -> no raw traceback", "Traceback" not in p.stderr, p.stderr[-200:])

    # a saved model has to load and predict again
    import joblib
    sys.path.insert(0, str(ROOT))
    bundle = joblib.load(pm)
    X = pd.read_csv(d("new_readings.csv"))[bundle["input_columns"]]
    check("saved model reloads and predicts", len(bundle["model"].predict(X)) == 20)

    # notebook is valid json
    nb = json.loads((ROOT / "notebook.ipynb").read_text(encoding="utf-8"))
    check("notebook.ipynb is valid (nbformat 4)", nb["nbformat"] == 4 and len(nb["cells"]) > 10)
    return results


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--list" in sys.argv:
        for i, sc in enumerate(S):
            print(f"{i:03d} [{sc['group']}] {sc['name']}")
        return
    build_data()
    chosen = [(i, sc) for i, sc in enumerate(S) if not args or any(sc["group"].startswith(a) for a in args)]
    only_extra = args == ["extra"]
    fails = 0
    if not only_extra:
        for i, sc in chosen:
            r = run_one(i, sc)
            mark = "PASS" if r["ok"] else "FAIL"
            print(f"{mark} {i:03d} [{sc['group']}] {sc['name']}  ({r['secs']:.1f}s)", flush=True)
            for pr in r["problems"]:
                print(f"       - {pr}")
            for n in r["notes"]:
                print(f"       . {n}")
            if not r["ok"]:
                fails += 1
                print("       output tail: " + " | ".join(r["text"].strip().splitlines()[-4:])[:400])
    if not args or only_extra:
        print("--- extra checks ---")
        for name, ok, detail in extra_checks():
            print(("PASS " if ok else "FAIL ") + name + (f"   [{detail}]" if (detail and not ok) else ""))
            fails += 0 if ok else 1
    print(f"\nFAILED: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
