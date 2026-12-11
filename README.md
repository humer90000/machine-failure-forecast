# machine-failure-forecast

Predict machine failures from sensor readings, compare a few classic ML models, and get a short PDF report out of it. Everything is driven by one YAML file, so you can point it at your own sensors and your own CSV without touching the code.

![Sample report](docs/report_preview.png)

*A sample report (made on synthetic demo data, see [the dataset note](#about-the-dataset)). The full PDF is in [`docs/sample_report.pdf`](docs/sample_report.pdf).*

## What it does

You give it a CSV with sensor columns and a "did it fail" column. It will:

1. load and clean the data (duplicates, gaps, junk values, leaky columns)
2. look at how each sensor behaves for normal vs. failed machines
3. train **Logistic Regression**, **Decision Tree** and **Random Forest** (and anything else from scikit-learn if you want)
4. score them on a held-out test set: accuracy, precision, recall, F1, ROC-AUC, confusion matrix
5. show which sensors the models actually lean on
6. save charts, tables, trained models and a short PDF

It was built around the public [AI4I 2020 Predictive Maintenance dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), but nothing in the code is tied to it.

### Why the boring details matter here

Failures are rare (about 3.4% of rows in AI4I). A model that always says "all fine" is 96.6% accurate and completely useless. So the report focuses on recall, precision and F1 for the failure class, and the code handles class imbalance for you. It also keeps the failure-type columns (TWF, HDF, PWF, OSF, RNF) out of the features, because they basically spell out the answer.

## Install

You need Python 3.9 or newer (developed and tested on 3.13).

```bash
git clone https://github.com/humer90000/machine-failure-forecast.git
cd machine-failure-forecast

python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux / Mac:  source .venv/bin/activate

pip install -r requirements.txt
```

## Run it

```bash
python main.py
```

On the first run it downloads the AI4I 2020 dataset to `data/ai4i2020.csv`. If the download is blocked (corporate proxy, no internet), grab the file by hand from the link above and save it under that name. Or just try the project right away on the bundled fake data:

```bash
python main.py --data data/demo_ai4i_like.csv
```

A full run takes around 15-20 seconds on a normal laptop.

### What you get

| File | What's inside |
|---|---|
| `outputs/report.pdf` | short report: data, method, results, charts |
| `outputs/model_comparison.csv` / `.md` | one row per model with all the scores |
| `outputs/feature_importance.csv` | importance of each sensor, per model |
| `outputs/plots/*.png` | every chart as a separate image |
| `outputs/used_config.yaml` | the exact settings of this run |
| `outputs/run_summary.json` | everything above in machine-readable form |
| `models/*.joblib` | trained models, `best_model.joblib` is the winner |

## Make it yours

All the knobs are in [`config.yaml`](config.yaml). Every setting has a comment explaining what it does and how it changes the result, so it's worth skimming once. The ones you'll touch most:

| I want to... | Change this |
|---|---|
| use my own CSV | `data.path` |
| predict a different column | `data.target` (and `data.positive_label`, the value that means "failure") |
| pick my sensors | `features.numeric` for numbers, `features.categorical` for labels |
| not pick them by hand | `features.auto_detect: true` |
| ignore id / timestamp columns | `data.id_columns` |
| keep out columns that give the answer away | `data.leakage_columns` |
| change the train/test split | `split.test_size` (0.2 means 20% test) |
| handle rare failures differently | `preprocessing.imbalance` (`class_weight`, `oversample`, `none`) |
| catch more failures (at the price of more false alarms) | lower `evaluation.decision_threshold`, or set `evaluation.primary_metric: recall` |
| let it pick the threshold | `evaluation.decision_threshold: auto` |
| switch models on/off, tweak them | the `models:` block |
| find better model settings | `tuning.enabled: true` (or `--tune`) |
| add a physics-based feature | `features.engineered` |

### Recipe 1: a totally different dataset

Say you have `pump_data.csv` with columns `vibration`, `pressure`, `temp_c`, `status`, where `status` is `OK` or `FAULT`:

```bash
python main.py --config none --data pump_data.csv --target status --positive-label FAULT
```

`--config none` ignores `config.yaml` and uses defaults, with column types detected automatically. For something you'll run repeatedly, copy `config.yaml`, edit the `data` and `features` sections and run `python main.py --config my_pump.yaml`.

Text labels in YAML go in quotes: `positive_label: "FAULT"`. An unquoted `yes` or `no` silently turns into `true`/`false`, which is not what you want.

### Recipe 2: your own derived sensors

Engineers usually know things the raw columns don't show. Define them as formulas (wrap names that have spaces or brackets in backticks):

```yaml
features:
  engineered:
    temp_diff: "`Process temperature [K]` - `Air temperature [K]`"
    power_w:   "`Torque [Nm]` * `Rotational speed [rpm]` * 2 * 3.14159 / 60"
```

They're added to the numeric features automatically, and `predict.py` recomputes them on new data.

### Recipe 3: a different model

Any scikit-learn classifier works without writing code. Give it a `class:` line:

```yaml
models:
  extra_trees:
    enabled: true
    class: sklearn.ensemble.ExtraTreesClassifier
    params: {n_estimators: 200}
```

Heads-up: a `models:` block in your config replaces the default list completely, so include every model you still want.

Built-in names you can just switch on: `gradient_boosting`, `svm`, `knn` (and `xgboost` / `lightgbm` if you installed them).

### Recipe 4: change one thing for one run

You don't have to edit the file for quick experiments:

```bash
python main.py --test-size 0.3
python main.py --set models.random_forest.params.n_estimators=500
python main.py --set preprocessing.imbalance=oversample --set evaluation.decision_threshold=auto
python main.py --tune --output results_tuned
```

### Command line reference

| Option | What it does |
|---|---|
| `--config PATH` | settings file (default `config.yaml`), or `none` for built-in defaults |
| `--data PATH` | CSV to use, overrides `data.path` |
| `--target NAME` | column to predict, overrides `data.target` |
| `--positive-label VALUE` | which target value means "failure" |
| `--output DIR` | where to put charts and reports |
| `--test-size 0.3` | share of rows held back for testing |
| `--tune` | search for better model settings (slower) |
| `--no-pdf` | skip the PDF |
| `--set key.sub=value` | override any setting, can be repeated |
| `--debug` | show the full technical error if something breaks |

## Use a trained model on new data

```bash
python predict.py --data new_readings.csv
```

It adds `failure_probability` and `failure_predicted` columns and writes `predictions.csv`. Options: `--model models/random_forest.joblib` to pick a specific model, `--threshold 0.3` to be more sensitive than what the model was trained with, `--output flagged.csv`.

The CSV needs the same sensor columns as the training data (no target column needed).

## Notebook

`notebook.ipynb` walks through the same steps one at a time, with the charts showing up right under each cell. There's a settings cell near the top where you can override any config value without editing the file. Start it with `jupyter notebook`.

## How it works

```
CSV -> clean -> train/test split -> [ fill gaps -> clip outliers -> scale -> one-hot -> MODEL ] -> test scores -> charts + report
```

The part in brackets is one scikit-learn `Pipeline`, so medians, scalers and the like are learned from the training rows only. Nothing from the test set leaks into training. "Training" itself is the single `model.fit(X_train, y_train)` call in `predmaint/train.py`; the rest is preparation and grading around it.

```
config.yaml            all settings, with comments
main.py                command line entry point
predict.py             score new data with a saved model
notebook.ipynb         step-by-step version
predmaint/
  config.py            reads + checks settings
  data.py              loading, cleaning, choosing columns
  preprocessing.py     gaps, outliers, scaling, encoding
  models.py            model catalogue, threshold wrapper
  train.py             split, tuning, fitting, cross-validation
  evaluate.py          metrics, confusion matrix, feature importance
  plots.py             all charts
  report.py            csv / markdown / pdf
  pipeline.py          glues the steps together
tools/                 demo data generator, notebook builder
tests/qa_runner.py     scenario tests
data/                  put your CSV here
```

### The scores in one paragraph

*Precision*: when the model raises an alarm, how often is it real. *Recall*: of all real failures, how many did it catch. *F1*: the balance of the two. *Accuracy*: share of all predictions that are right (misleading when failures are rare). The model really outputs a failure probability, and `evaluation.decision_threshold` is the line above which it raises an alarm. Lower it and you catch more failures but get more false alarms. `permutation importance` shuffles one sensor at a time and measures how much the score drops, so a big drop means the model relies on that sensor.

## About the dataset

AI4I 2020 is itself **synthetic**: it was generated to look like real machine data, with failure rules built in. So what you learn from it is about the method, not about real equipment.

The sample report and `data/demo_ai4i_like.csv` come from `tools/make_demo_data.py`, a small generator with the same columns and similar failure rules. It is **not** the real dataset. It's there so you can try everything offline and in tests.

## Tests

```bash
python tests/qa_runner.py          # ~100 scenarios, around 10 minutes
python tests/qa_runner.py neg      # only the "bad input should fail politely" group
python tests/qa_runner.py --list
```

They cover odd inputs (missing values, text labels, other separators, tiny datasets, typos in the config, broken formulas), every preprocessing / metric / threshold option, tuning, and a `predict.py` round trip. They also check that the same seed gives identical results.

## Troubleshooting

| You see | Do this |
|---|---|
| `Data file not found` | check `data.path`, or let it download (needs internet) |
| `Target column '...' not found` | the name must match the CSV header exactly, spaces and brackets included |
| `These columns from your config were not found` | typo in `features.numeric` / `features.categorical` |
| `... is not valid. Choose one of: [...]` | the message lists the allowed values |
| `Only one column was found` | wrong separator, set `data.separator` to `;` or `\t` |
| warning: `almost perfectly correlated with the target` | probably leakage, add that column to `data.leakage_columns` |
| warning: `did not fully converge` | raise `max_iter` for that model, or keep `scaling: standard` |
| it's slow | fewer `n_estimators`, `tuning.enabled: false`, shorter `plots.include`, or `performance.n_jobs: -1` |

Add `--debug` to any command to get the full traceback.

## Limitations

- Binary problems only. A multi-class target is turned into "this class vs. everything else".
- One train/test split is one opinion. Look at the cross-validation column in the report and try a few `split.random_seed` values before trusting small differences.
- Tested on Python 3.13 with scikit-learn 1.9, pandas 3 and matplotlib 3.11. Other versions that satisfy `requirements.txt` should work but weren't tried.
- The automatic download of the AI4I file needs internet access to archive.ics.uci.edu.

## License

MIT, see [LICENSE](LICENSE).
