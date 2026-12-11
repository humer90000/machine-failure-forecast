"""Preprocessing: fill gaps, clip outliers, scale, one-hot encode.

It all lives inside a sklearn Pipeline on purpose. Medians, means and bounds
are learned from the training rows only and then reused on the test rows,
so nothing leaks from test into train.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Pulls extreme values back to a limit. Never drops rows.

    iqr    -> limits are Q1 - k*IQR and Q3 + k*IQR
    zscore -> limits are mean +/- z*std
    """

    def __init__(self, method="iqr", iqr_factor=1.5, zscore_limit=3.0):
        self.method = method
        self.iqr_factor = iqr_factor
        self.zscore_limit = zscore_limit

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.method == "iqr":
            q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
            spread = q3 - q1
            self.lower_ = q1 - self.iqr_factor * spread
            self.upper_ = q3 + self.iqr_factor * spread
        else:
            mean = np.nanmean(X, axis=0)
            std = np.nanstd(X, axis=0)
            std[std == 0] = 1.0  # constant column, avoid a zero-width window
            self.lower_ = mean - self.zscore_limit * std
            self.upper_ = mean + self.zscore_limit * std
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


def _make_scaler(name):
    return {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
    }.get(name)  # "none" ends up as None


def _make_onehot():
    # the argument got renamed in sklearn 1.2, so try the new name first
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(cfg, numeric, categorical):
    pcfg = cfg["preprocessing"]

    strategy = pcfg["missing_values"]
    if strategy not in ("median", "mean", "most_frequent"):
        strategy = "median"  # "drop" already removed the rows earlier, this is just a safety net
    num_steps = [("impute", SimpleImputer(strategy=strategy))]
    if pcfg["outliers"] != "none":
        num_steps.append(
            (
                "clip",
                OutlierClipper(
                    method=pcfg["outliers"],
                    iqr_factor=pcfg["iqr_factor"],
                    zscore_limit=pcfg["zscore_limit"],
                ),
            )
        )
    scaler = _make_scaler(pcfg["scaling"])
    if scaler is not None:
        num_steps.append(("scale", scaler))

    parts = []
    if numeric:
        parts.append(("num", Pipeline(num_steps), list(numeric)))
    if categorical:
        cat_steps = [("impute", SimpleImputer(strategy="most_frequent")), ("onehot", _make_onehot())]
        parts.append(("cat", Pipeline(cat_steps), list(categorical)))
    return ColumnTransformer(parts, remainder="drop")


def transformed_feature_names(fitted_preprocessor, numeric, categorical):
    """Column names after preprocessing + a map back to the original column.

    One-hot turns 'Type' into Type_L, Type_M, Type_H. The map lets us add them
    back together when we talk about importance.
    """
    names, origin = [], {}
    for col in numeric:
        names.append(col)
        origin[col] = col
    if categorical:
        ohe = fitted_preprocessor.named_transformers_["cat"].named_steps["onehot"]
        for full_name in ohe.get_feature_names_out(categorical):
            names.append(full_name)
            # longest matching prefix wins (so "Type" doesn't swallow "Type_2_x")
            matches = [c for c in categorical if full_name.startswith(c + "_")]
            origin[full_name] = max(matches, key=len) if matches else full_name
    return names, origin
