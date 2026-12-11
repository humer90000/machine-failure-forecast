"""Loading the csv, cleaning it up and picking the feature columns.

prepare_dataset(cfg) is the one you want. It gives back
    X     features only
    y     0/1 target (1 = the bad thing, e.g. a failure)
    info  a dict about what happened, the report uses it
"""

import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from .utils import log, resolve_path, warn


class DataError(Exception):
    """The data doesn't match what the config says."""


def download_dataset(url, dest):
    log(f"Downloading dataset from {url} ...")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            blob = response.read()
    except Exception as exc:  # could be anything: dns, proxy, timeout...
        raise DataError(
            f"Could not download the dataset ({exc}).\n"
            f"Please download it by hand from:\n  {url}\n"
            f"and save the CSV file as:\n  {dest}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if blob[:2] == b"PK":  # zip magic bytes
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csvs:
                raise DataError("The downloaded zip file has no .csv inside.")
            dest.write_bytes(zf.read(csvs[0]))
    else:
        dest.write_bytes(blob)
    log(f"Saved to {dest}")


def load_dataframe(cfg):
    dcfg = cfg["data"]
    path = resolve_path(dcfg["path"])
    if not path.exists():
        if dcfg.get("download_url"):
            download_dataset(dcfg["download_url"], path)
        else:
            raise DataError(f"Data file not found: {path}\nCheck data.path in your config.")
    try:
        df = pd.read_csv(path, sep=dcfg["separator"])
    except pd.errors.EmptyDataError:
        raise DataError(f"The file is empty: {path}")
    except pd.errors.ParserError as exc:
        raise DataError(f"Could not read {path.name} as a table: {exc}\nCheck data.separator.")
    df.columns = [str(c).strip() for c in df.columns]  # stray spaces in headers bite later
    if len(df) == 0:
        raise DataError(f"The file has a header but no rows: {path}")
    # everything landed in one column -> almost always the wrong separator
    if df.shape[1] == 1 and any(s in df.columns[0] for s in (";", "\t", "|")):
        raise DataError(
            f"Only one column was found ('{df.columns[0][:60]}...'). The separator is probably wrong - "
            "set data.separator to \";\" (semicolon), \"\\t\" (tab) or \"|\"."
        )
    log(f"Loaded {len(df):,} rows x {df.shape[1]} columns from {path.name}")
    return df


def make_binary_target(series, positive_label):
    if pd.api.types.is_numeric_dtype(series):
        try:
            pos = float(positive_label)
        except (TypeError, ValueError):
            raise DataError(
                f"The target column is numeric but positive_label is '{positive_label}'. "
                "Use a number, for example 1."
            )
        y = (series == pos).astype(int)
    elif isinstance(positive_label, bool):
        # yaml quietly turns an unquoted yes/no into True/False, so if the column
        # has words in it, accept the usual spellings
        words = series.astype(str).str.strip().str.lower()
        yes_words = {"yes", "y", "true", "t", "on", "1"} if positive_label else {"no", "n", "false", "f", "off", "0"}
        y = words.isin(yes_words).astype(int)
    else:
        y = (series.astype(str).str.strip() == str(positive_label).strip()).astype(int)
    if y.sum() == 0:
        sample = list(pd.Series(series.dropna().unique()).astype(str).head(6))
        raise DataError(
            f"No row has target == {positive_label!r}. Check data.positive_label "
            f"(values found in the target column include: {sample}). "
            "Tip: in config.yaml put text labels in quotes, e.g. positive_label: \"yes\"."
        )
    if y.sum() == len(y):
        raise DataError("Every row is positive. The model needs both classes to learn.")
    return y


def add_engineered_features(df, engineered):
    # formulas like  temp_diff: "`A` - `B`"  (backticks needed when names have spaces/brackets)
    df = df.copy()
    for name, expression in (engineered or {}).items():
        try:
            df[name] = df.eval(expression)
        except Exception as exc:
            raise DataError(
                f"Could not compute engineered feature '{name}' from: {expression}\n"
                f"Reason: {exc}\n"
                "Tip: wrap column names that contain spaces or brackets in backticks, "
                "like `Torque [Nm]`."
            )
    return df


def _choose_columns(df, cfg, banned):
    fcfg = cfg["features"]
    engineered = list(fcfg["engineered"].keys())
    numeric, categorical = [], []

    use_auto = fcfg["auto_detect"] or (not fcfg["numeric"] and not fcfg["categorical"])
    if use_auto:
        log("Detecting column types automatically ...")
        for col in df.columns:
            if col in banned:
                continue
            if pd.api.types.is_bool_dtype(df[col]) or pd.api.types.is_numeric_dtype(df[col]):
                numeric.append(col)
            else:
                n_unique = df[col].nunique(dropna=True)
                if n_unique <= fcfg["max_categories"]:
                    categorical.append(col)
                else:
                    warn(
                        f"Column '{col}' is text with {n_unique} different values - skipped "
                        f"(limit is features.max_categories = {fcfg['max_categories']})."
                    )
    else:
        wanted = list(fcfg["numeric"]) + list(fcfg["categorical"])
        missing = [c for c in wanted if c not in df.columns]
        if missing:
            raise DataError(
                f"These columns from your config were not found in the data: {missing}\n"
                f"Columns available: {list(df.columns)}"
            )
        for col in fcfg["numeric"]:
            if col in banned:
                warn(f"'{col}' is listed as a feature but is also an id/leakage/target column - removed.")
            else:
                numeric.append(col)
        for col in fcfg["categorical"]:
            if col in banned:
                warn(f"'{col}' is listed as a feature but is also an id/leakage/target column - removed.")
            else:
                categorical.append(col)
        for col in engineered:  # formula columns always count as numeric
            if col not in numeric:
                numeric.append(col)

    return numeric, categorical


def prepare_dataset(cfg):
    dcfg = cfg["data"]
    target = dcfg["target"]
    df = load_dataframe(cfg)
    info = {"rows_raw": int(len(df)), "columns_raw": int(df.shape[1])}

    if target not in df.columns:
        raise DataError(
            f"Target column '{target}' not found.\nColumns available: {list(df.columns)}"
        )

    # duplicates first, they can end up in both train and test and flatter the score
    if dcfg["drop_duplicates"]:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        info["duplicates_removed"] = int(before - len(df))
        if before != len(df):
            log(f"Removed {before - len(df)} duplicate rows.")
    else:
        info["duplicates_removed"] = 0

    # optional random subset, nice for quick tries
    if dcfg["sample_rows"]:
        n = min(int(dcfg["sample_rows"]), len(df))
        df = df.sample(n=n, random_state=cfg["split"]["random_seed"]).reset_index(drop=True)
        log(f"Using a random sample of {n:,} rows (data.sample_rows).")

    # no label = no use
    n_bad_target = int(df[target].isna().sum())
    if n_bad_target:
        warn(f"Dropping {n_bad_target} rows with an empty target value.")
        df = df[df[target].notna()].reset_index(drop=True)
    info["rows_without_target"] = n_bad_target

    y = make_binary_target(df[target], dcfg["positive_label"])

    df = add_engineered_features(df, cfg["features"]["engineered"])

    # ids / leakage / target never become features
    banned = set(dcfg["id_columns"]) | set(dcfg["leakage_columns"]) | {target}
    present_banned = [c for c in banned if c in df.columns and c != target]
    info["removed_id_or_leakage"] = sorted(present_banned)
    numeric, categorical = _choose_columns(df, cfg, banned)

    # a "numeric" column might still be text underneath (e.g. 'abc' in a sensor column)
    for col in numeric:
        if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            converted = pd.to_numeric(df[col], errors="coerce")
            introduced = int(converted.isna().sum() - df[col].isna().sum())
            if introduced:
                warn(f"Column '{col}': {introduced} values were not numbers and became empty.")
            df[col] = converted.astype(float)

    # columns with one single value tell the model nothing
    constant = [c for c in numeric + categorical if df[c].nunique(dropna=True) <= 1]
    for col in constant:
        warn(f"Column '{col}' has a single value - removed.")
    numeric = [c for c in numeric if c not in constant]
    categorical = [c for c in categorical if c not in constant]
    info["constant_columns_removed"] = constant

    if not numeric and not categorical:
        raise DataError("No usable feature columns are left. Check the features section of your config.")

    # leakage sniff test: a feature that's ~identical to the target is suspicious
    suspicious = []
    for col in numeric:
        series = df[col]
        if series.notna().sum() > 10 and series.std() > 0:
            corr = np.corrcoef(series.fillna(series.median()), y)[0, 1]
            if abs(corr) > 0.98:
                suspicious.append(col)
    for col in suspicious:
        warn(
            f"Column '{col}' is almost perfectly correlated with the target. "
            "That usually means data leakage (the column gives the answer away). "
            "Consider adding it to data.leakage_columns."
        )
    info["suspicious_leakage"] = suspicious

    n_pos = int(y.sum())
    if len(y) < 200 or n_pos < 20:
        warn(
            f"Very little data: {len(y)} rows with only {n_pos} positive cases. "
            "Scores will jump around a lot and should not be trusted."
        )

    X = df[numeric + categorical].copy()
    for col in categorical:
        X[col] = X[col].astype(object).where(X[col].notna(), np.nan)

    # only drop rows here if the user asked for it, otherwise the imputer handles gaps later
    if cfg["preprocessing"]["missing_values"] == "drop":
        keep = ~X.isna().any(axis=1)
        info["rows_dropped_missing"] = int((~keep).sum())
        X, y = X[keep], y[keep]
    else:
        info["rows_dropped_missing"] = 0
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True).rename("target")

    info.update(
        {
            "rows_used": int(len(X)),
            "numeric_features": numeric,
            "categorical_features": categorical,
            "missing_cells": int(X.isna().sum().sum()),
            "class_counts": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
            "positive_rate": float(y.mean()),
            "target_column": target,
            "positive_label": dcfg["positive_label"],
        }
    )
    log(
        f"Ready: {len(X):,} rows, {len(numeric)} numeric + {len(categorical)} categorical features, "
        f"positive class = {y.mean() * 100:.2f}%"
    )
    return X, y, info
