#!/usr/bin/env python
"""Run a saved model on new sensor readings.

  python predict.py --data new_readings.csv
  python predict.py --data new_readings.csv --model models/random_forest.joblib --output flagged.csv

The csv needs the same sensor columns the model was trained on (no target column
needed). You get your file back with two extra columns:
  failure_probability   0..1
  failure_predicted     1 if the probability reached the model's threshold
"""

import argparse
import sys

import joblib
import pandas as pd

from predmaint.data import add_engineered_features
from predmaint.utils import resolve_path


def main():
    p = argparse.ArgumentParser(description="Score new data with a saved model.")
    p.add_argument("--data", required=True, help="CSV file with new sensor readings")
    p.add_argument("--model", default="models/best_model.joblib", help="which saved model to use")
    p.add_argument("--output", default="predictions.csv", help="where to save the results")
    p.add_argument("--threshold", type=float, help="use this threshold instead of the saved one")
    args = p.parse_args()

    model_path, data_path = resolve_path(args.model), resolve_path(args.data)
    if not model_path.exists():
        print(f"[ERROR] Model file not found: {model_path}\nRun  python main.py  first to train and save models.", file=sys.stderr)
        sys.exit(1)
    if not data_path.exists():
        print(f"[ERROR] Data file not found: {data_path}", file=sys.stderr)
        sys.exit(1)

    bundle = joblib.load(model_path)
    cfg = bundle["config"]
    df = pd.read_csv(data_path, sep=cfg["data"]["separator"])
    df.columns = [str(c).strip() for c in df.columns]

    # same formula columns as in training, otherwise the model won't find its inputs
    full = add_engineered_features(df, cfg["features"]["engineered"])
    missing = [c for c in bundle["input_columns"] if c not in full.columns]
    if missing:
        print(f"[ERROR] These columns are missing in {args.data}: {missing}", file=sys.stderr)
        sys.exit(1)

    X = full[bundle["input_columns"]]
    proba = bundle["model"].predict_proba(X)[:, 1]
    threshold = args.threshold if args.threshold is not None else bundle["threshold"]

    out = df.copy()
    out["failure_probability"] = proba.round(4)
    out["failure_predicted"] = (proba >= threshold).astype(int)
    out.to_csv(resolve_path(args.output), index=False)
    print(f"Model: {bundle['model_name']}  |  threshold: {threshold}")
    print(f"{int(out['failure_predicted'].sum())} of {len(out)} rows flagged as likely failures.")
    print(f"Saved: {resolve_path(args.output)}")


if __name__ == "__main__":
    main()
