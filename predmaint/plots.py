"""Charts.

Every plot function does one of two things:
  save_to="file.png"  -> saves the picture and closes it (main.py does this)
  save_to=None        -> hands back the figure (handy in the notebook)

One fixed palette so a model keeps its colour across all charts. Classes are
always blue (normal) and orange (failure).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# colour-blind friendly order, made for a white background
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CLASS_COLORS = {0: SERIES[0], 1: SERIES[1]}  # 0 = normal, 1 = failure
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#338ced", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#257de0", "#efefef", "#ec4647"])

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": INK_SOFT,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.frameon": False,
    }
)


def model_colors(names):
    # same model -> same colour everywhere (order of the config)
    return {n: SERIES[i % len(SERIES)] for i, n in enumerate(names)}


def pretty(name):
    return str(name).replace("_", " ").title()


def _clean_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _finish(fig, save_to, dpi):
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return None
    return fig


def _grid(n, ncols=3, cell=(4.2, 3.0)):
    ncols = min(ncols, max(n, 1))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell[0] * ncols, cell[1] * nrows), squeeze=False)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.axis("off")  # hide the leftover empty cells
    return fig, flat[:n]


# ---- exploring the data ----------------------------------------------------
def plot_target_balance(y, label_names=("Normal", "Failure"), save_to=None, dpi=150):
    counts = [int((y == 0).sum()), int((y == 1).sum())]
    total = sum(counts)
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    bars = ax.barh(label_names[::-1], counts[::-1], color=[CLASS_COLORS[1], CLASS_COLORS[0]], height=0.5,
                   edgecolor="white", linewidth=1.5)
    for bar, c in zip(bars, counts[::-1]):
        ax.text(bar.get_width() + total * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{c:,}  ({c / total * 100:.1f}%)", va="center", color=INK)
    ax.set_xlim(0, total * 1.28)
    ax.set_xlabel("Number of rows")
    ax.set_title("Class balance: how rare are failures?", loc="left")
    _clean_axes(ax, "x")
    return _finish(fig, save_to, dpi)


def plot_distributions(X, y, numeric, save_to=None, dpi=150, max_features=12):
    cols = list(numeric)[:max_features]
    fig, axes = _grid(len(cols))
    for ax, col in zip(axes, cols):
        # cut the extreme 1% so one spike doesn't squash the whole histogram
        lo, hi = np.nanpercentile(X[col], [0.5, 99.5])
        bins = np.linspace(lo, hi, 36) if hi > lo else 20
        for cls, label in ((0, "Normal"), (1, "Failure")):
            ax.hist(X.loc[y == cls, col].dropna(), bins=bins, density=True, histtype="stepfilled",
                    alpha=0.35, color=CLASS_COLORS[cls], linewidth=0)
            ax.hist(X.loc[y == cls, col].dropna(), bins=bins, density=True, histtype="step",
                    color=CLASS_COLORS[cls], linewidth=2, label=label)
        ax.set_title(col, fontsize=9.5)
        ax.set_yticks([])
        _clean_axes(ax, None)
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("How each sensor is distributed, normal vs failure (density)", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    return _finish(fig, save_to, dpi)


def plot_boxplots(X, y, numeric, save_to=None, dpi=150, max_features=12):
    cols = list(numeric)[:max_features]
    fig, axes = _grid(len(cols))
    for ax, col in zip(axes, cols):
        data = [X.loc[y == 0, col].dropna(), X.loc[y == 1, col].dropna()]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                        medianprops={"color": INK, "linewidth": 1.6},
                        whiskerprops={"color": "#9c9c9c"}, capprops={"color": "#9c9c9c"})
        for patch, cls in zip(bp["boxes"], (0, 1)):
            patch.set_facecolor(CLASS_COLORS[cls])
            patch.set_alpha(0.55)
            patch.set_edgecolor(CLASS_COLORS[cls])
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Normal", "Failure"])
        ax.set_title(col, fontsize=9.5)
        _clean_axes(ax, "y")
    fig.suptitle("Sensor values by class (box = middle 50%, line = median)", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    return _finish(fig, save_to, dpi)


def plot_correlation(X, y, numeric, save_to=None, dpi=150):
    df = X[list(numeric)].copy()
    df["TARGET (failure)"] = y.values
    corr = df.corr().fillna(0)
    n = len(corr)
    fig, ax = plt.subplots(figsize=(max(5.5, 0.9 * n + 2), max(4.5, 0.8 * n + 1.5)))
    im = ax.imshow(corr.values, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(corr.columns, fontsize=8.5)
    for i in range(n):
        for j in range(n):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("correlation  (blue = move opposite, red = move together)", color=INK_SOFT, fontsize=8)
    cbar.outline.set_visible(False)
    ax.set_title("Which sensors move together, and with failure?", loc="left")
    for side in ax.spines.values():
        side.set_visible(False)
    return _finish(fig, save_to, dpi)


# ---- results ---------------------------------------------------------------
def _draw_confusion(ax, metrics, title):
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)  # colour = share of the real class
    ax.imshow(row_pct, cmap=SEQ, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{row_pct[i, j] * 100:.1f}% of row", ha="center", va="center",
                    fontsize=9, color="white" if row_pct[i, j] > 0.5 else INK)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted\nnormal", "Predicted\nfailure"], fontsize=8.5)
    ax.set_yticklabels(["Actually\nnormal", "Actually\nfailure"], fontsize=8.5)
    ax.set_title(title, fontsize=10)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)


def plot_confusion_matrix(metrics, name, save_to=None, dpi=150):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    _draw_confusion(ax, metrics, pretty(name))
    return _finish(fig, save_to, dpi)


def plot_confusion_matrices(results, save_to=None, dpi=150):
    names = list(results)
    fig, axes = _grid(len(names), ncols=3, cell=(4.2, 3.8))
    for ax, name in zip(axes, names):
        _draw_confusion(ax, results[name]["metrics"], pretty(name))
    fig.suptitle("Confusion matrices on the test set (colour = share of each actual class)", x=0.01,
                 ha="left", fontweight="bold", color=INK)
    return _finish(fig, save_to, dpi)


def plot_metric_comparison(table, save_to=None, dpi=150):
    metrics = ["accuracy", "precision", "recall", "f1"]
    names = list(table["model"])
    colors = model_colors(names)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    width = 0.8 / len(names)
    x = np.arange(len(metrics))
    for i, name in enumerate(names):
        vals = [float(table.loc[table["model"] == name, m].iloc[0]) for m in metrics]
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width * 0.92, color=colors[name],
                      edgecolor="white", linewidth=1.5, label=pretty(name))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (higher is better)")
    ax.set_title("Model comparison on the test set", loc="left")
    ax.legend(ncol=len(names), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    _clean_axes(ax, "y")
    return _finish(fig, save_to, dpi)


def plot_roc_pr(results, y_test, save_to=None, dpi=150):
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    colors = model_colors(list(results))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["test_proba"])
        ax1.plot(fpr, tpr, color=colors[name], linewidth=2, label=f"{pretty(name)} (AUC {auc(fpr, tpr):.3f})")
        prec, rec, _ = precision_recall_curve(y_test, res["test_proba"])
        ax2.plot(rec, prec, color=colors[name], linewidth=2, label=f"{pretty(name)} (AP {res['metrics']['pr_auc']:.3f})")
    ax1.plot([0, 1], [0, 1], color="#bdbdbd", linewidth=1.2, linestyle="--")
    base = float(np.mean(y_test))
    ax2.axhline(base, color="#bdbdbd", linewidth=1.2, linestyle="--")  # what random guessing would give
    ax1.set(xlabel="False alarm rate", ylabel="Failures caught (recall)", xlim=(0, 1), ylim=(0, 1.02))
    ax2.set(xlabel="Recall (failures caught)", ylabel="Precision (alarms that were real)", xlim=(0, 1), ylim=(0, 1.02))
    ax1.set_title("ROC curve", loc="left")
    ax2.set_title("Precision-Recall curve (dashed = random guessing)", loc="left")
    for ax in (ax1, ax2):
        ax.legend(loc="lower right" if ax is ax1 else "lower left", fontsize=8.5)
        _clean_axes(ax, "both")
    return _finish(fig, save_to, dpi)


def _importance_bars(ax, tables, top_n, value_col, xlabel, title, colors):
    # rank features by the best score any model gave them
    all_feats = {}
    for df in tables.values():
        for f, v in zip(df["feature"], df[value_col]):
            all_feats[f] = max(all_feats.get(f, -np.inf), v)
    feats = sorted(all_feats, key=all_feats.get, reverse=True)[:top_n][::-1]
    names = list(tables)
    height = 0.8 / len(names)
    for i, name in enumerate(names):
        lookup = dict(zip(tables[name]["feature"], tables[name][value_col]))
        vals = [lookup.get(f, 0.0) for f in feats]
        ypos = np.arange(len(feats)) + i * height - 0.4 + height / 2
        ax.barh(ypos, vals, height * 0.92, color=colors[name], edgecolor="white", linewidth=1.2, label=pretty(name))
    ax.set_yticks(np.arange(len(feats)))
    ax.set_yticklabels(feats, fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="lower right", fontsize=8.5)
    _clean_axes(ax, "x")


def plot_importance_permutation(tables, top_n=10, metric="f1", save_to=None, dpi=150):
    colors = model_colors(list(tables))
    n_feats = len({f for df in tables.values() for f in df["feature"]})
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.55 * min(top_n, n_feats) + 1.6)))
    _importance_bars(ax, tables, top_n, "importance", f"Drop in test {metric.upper()} when the sensor is shuffled",
                     "Which sensors does each model rely on? (permutation importance)", colors)
    return _finish(fig, save_to, dpi)


def plot_importance_native(tables, top_n=10, save_to=None, dpi=150):
    if not tables:
        return None
    colors = model_colors(list(tables))
    n_feats = len({f for df in tables.values() for f in df["feature"]})
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.55 * min(top_n, n_feats) + 1.6)))
    _importance_bars(ax, tables, top_n, "importance", "Share of the model's total importance",
                     "Built-in importance (trees: split gain, linear: |coefficient|)", colors)
    return _finish(fig, save_to, dpi)
