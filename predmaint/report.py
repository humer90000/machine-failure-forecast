"""Writes the results down: csv, markdown and a short pdf.

The sentences in the report are built from the numbers, so they always match
whatever data and settings you ran with.
"""

import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

from .plots import pretty
from .utils import log


def build_findings(ctx):
    """Plain sentences about what the numbers say. First two are about the data itself."""
    cfg, info, table = ctx["cfg"], ctx["info"], ctx["table"]
    primary = cfg["evaluation"]["primary_metric"]
    best = table.iloc[0]
    rate = info["positive_rate"]
    n_feat = len(info["numeric_features"]) + len(info["categorical_features"])
    out = []

    out.append(
        f"The dataset has {info['rows_used']:,} rows and {n_feat} input features. "
        f"Only {rate * 100:.2f}% of the rows are positive cases (failures)."
    )
    if rate < 0.2:
        out.append(
            f"Because the classes are so unbalanced, accuracy is misleading: a model that always answers "
            f"'no failure' would already score {(1 - rate) * 100:.1f}% accuracy. Recall, precision and F1 "
            f"for the failure class are the numbers that matter."
        )

    out.append(
        f"Best model by {primary.upper()}: {pretty(best['model'])} ({primary.upper()} = {best[primary]:.3f}, "
        f"recall = {best['recall']:.3f}, precision = {best['precision']:.3f}). On the test set it caught "
        f"{int(best['tp'])} of {int(best['tp'] + best['fn'])} real failures and raised {int(best['fp'])} false alarms."
    )

    top_recall = table.sort_values("recall", ascending=False).iloc[0]
    if top_recall["model"] != best["model"]:
        out.append(
            f"{pretty(top_recall['model'])} catches the most failures (recall = {top_recall['recall']:.3f}) "
            f"but with precision {top_recall['precision']:.3f}. If missing a failure is very costly, "
            f"it may be the better practical choice."
        )

    # train score far above test score = the model memorised the training data
    for _, row in table.iterrows():
        gap = row[f"train_{primary}"] - row[primary]
        if gap > 0.15:
            out.append(
                f"{pretty(row['model'])} scores {row[f'train_{primary}']:.3f} on the training data but only "
                f"{row[primary]:.3f} on the test data ({primary.upper()}). That gap is a sign of overfitting."
            )

    perm = ctx["perm"].get(best["model"])
    if perm is not None:
        top = perm[perm["importance"] > 0].head(3)
        if len(top):
            names = ", ".join(f"{r.feature} ({r.importance:.3f})" for r in top.itertuples())
            out.append(
                f"The most important inputs for {pretty(best['model'])} (drop in test {primary.upper()} when shuffled) "
                f"are: {names}."
            )

    corr = ctx.get("target_corr")
    if corr is not None and len(corr):
        top = corr.head(3)
        names = ", ".join(f"{k} (r = {v:+.2f})" for k, v in top.items())
        out.append(f"Strongest straight-line relationships between a sensor and failure: {names}.")

    out.append(
        "Limits of this study: results come from one train/test split, so small differences between models "
        "can be luck (see the cross-validation columns in the table). Real machines may behave differently "
        "from the data used here."
    )
    return out


def _methodology(ctx):
    cfg, info = ctx["cfg"], ctx["info"]
    p, s, e = cfg["preprocessing"], cfg["split"], cfg["evaluation"]
    steps = [
        f"Data: {info['rows_raw']:,} rows loaded; {info['duplicates_removed']} duplicates removed; "
        f"{info['rows_dropped_missing']} rows dropped for missing values; {info['missing_cells']} empty cells left to fill.",
        f"Target: column '{info['target_column']}', positive class = {info['positive_label']}.",
        f"Inputs: {len(info['numeric_features'])} numeric ({', '.join(info['numeric_features'])}) and "
        f"{len(info['categorical_features'])} categorical ({', '.join(info['categorical_features']) or 'none'}).",
    ]
    if info["removed_id_or_leakage"]:
        steps.append(
            "Removed on purpose (ids or columns that would give the answer away): "
            + ", ".join(info["removed_id_or_leakage"]) + "."
        )
    steps += [
        f"Preprocessing: missing values = {p['missing_values']}; outliers = {p['outliers']}; scaling = {p['scaling']}; "
        f"categorical columns one-hot encoded. All values are learned from training rows only.",
        f"Imbalance handling: {p['imbalance']}.",
        f"Split: {int((1 - s['test_size']) * 100)}% train / {int(round(s['test_size'] * 100))}% test, "
        f"stratified = {s['stratify']}, random seed = {s['random_seed']}.",
        f"Models: {', '.join(pretty(m) for m in ctx['results'])}. "
        f"Hyper-parameter tuning: {'on (' + cfg['tuning']['method'] + ' search)' if cfg['tuning']['enabled'] else 'off'}.",
        f"Decision threshold: {e['decision_threshold']}. Main metric: {e['primary_metric'].upper()}. "
        f"Cross-validation folds on the training data: {e['cv_folds']}.",
    ]
    return steps


def _md_table(df):
    # tiny hand-rolled markdown table so we don't need another dependency
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_markdown(ctx, path):
    table = ctx["table"]
    show = table[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn"]]
    text = [f"# {ctx['cfg']['output']['report_title']}", ""]
    if ctx["cfg"]["project"]["data_note"]:
        text += [f"> {ctx['cfg']['project']['data_note']}", ""]
    text += ["## Model comparison (test set)", "", _md_table(show), "", "## Key findings", ""]
    text += [f"- {f}" for f in build_findings(ctx)]
    text += ["", "## Method", ""] + [f"- {m}" for m in _methodology(ctx)]
    Path(path).write_text("\n".join(text) + "\n", encoding="utf-8")


def write_pdf(ctx, path):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import (CondPageBreak, Image, KeepTogether, ListFlowable, ListItem, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    cfg, info, table, plots = ctx["cfg"], ctx["info"], ctx["table"], ctx["plots"]
    ink, navy = colors.HexColor("#191919"), colors.HexColor("#0e3d7e")

    # DejaVu ships with matplotlib, and unlike the built-in pdf fonts it can show
    # cyrillic / accents in column names
    font, font_bold = "Helvetica", "Helvetica-Bold"
    try:
        import matplotlib
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont

        ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        pdfmetrics.registerFont(TTFont("DejaVu", str(ttf / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(ttf / "DejaVuSans-Bold.ttf")))
        font, font_bold = "DejaVu", "DejaVu-Bold"
    except Exception:
        pass  # no luck, built-in font it is (latin letters only)

    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontName=font, fontSize=9.5, leading=13.5, textColor=ink)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#666666"))
    h1 = ParagraphStyle("h1", parent=base["Title"], fontName=font_bold, fontSize=20, leading=24, textColor=navy, alignment=0)
    h2 = ParagraphStyle("h2", parent=base["Heading2"], fontName=font_bold, fontSize=13, leading=16, textColor=navy, spaceBefore=10, spaceAfter=4)
    note = ParagraphStyle("note", parent=body, backColor=colors.HexColor("#fff4d6"), borderPadding=6, borderColor=colors.HexColor("#f2a600"), borderWidth=0.8, spaceBefore=6, spaceAfter=8)

    page_w = A4[0] - 3.4 * cm

    def img(key, max_h=11 * cm, width=None):
        # keeps the aspect ratio, fits inside both max width and max height
        p = plots.get(key)
        if not p or not Path(p).exists():
            return []
        w, h = ImageReader(str(p)).getSize()
        target_w = min(width or page_w, page_w)
        scale = min(target_w / w, max_h / h)
        return [Image(str(p), width=w * scale, height=h * scale), Spacer(1, 6)]

    def bullets(items):
        return ListFlowable([ListItem(Paragraph(escape(i), body), leftIndent=10) for i in items],
                            bulletType="bullet", bulletFontSize=6, leftIndent=12)

    story = [Paragraph(escape(cfg["output"]["report_title"]), h1)]
    meta = datetime.date.today().isoformat() + (f"  |  {escape(cfg['output']['author'])}" if cfg["output"]["author"] else "")
    story += [Paragraph(meta, small), Spacer(1, 4)]
    if cfg["project"]["description"]:
        story.append(Paragraph(escape(cfg["project"]["description"]), body))
    if cfg["project"]["data_note"]:
        story.append(Paragraph("<b>Note:</b> " + escape(cfg["project"]["data_note"]), note))

    # section 1: the data
    story.append(Paragraph("1. Data and exploration", h2))
    story.append(bullets([build_findings(ctx)[0]] + ([build_findings(ctx)[1]] if info["positive_rate"] < 0.2 else [])))
    story += img("target_balance", max_h=4 * cm, width=page_w * 0.8)
    if "distributions" in plots or "correlation" in plots:
        story.append(Paragraph(
            "The charts below show how each sensor behaves when the machine is normal (blue) and when it fails (orange). "
            "Where the two shapes separate, that sensor carries a signal about failure. The heatmap shows which sensors "
            "move together; the last row/column is the failure label itself.", body))
    story += img("distributions", max_h=10.5 * cm)
    story += img("correlation", max_h=9.5 * cm, width=page_w * 0.75)

    # section 2: method
    story.append(CondPageBreak(7 * cm))
    story.append(Paragraph("2. Methodology", h2))
    story.append(bullets(_methodology(ctx)))

    # section 3: the comparison table + charts
    story.append(CondPageBreak(10 * cm))
    story.append(Paragraph("3. Model comparison", h2))
    primary = cfg["evaluation"]["primary_metric"]
    head = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC AUC", f"CV {primary.upper()}"]
    rows = [head]
    for _, r in table.iterrows():
        cv = r[f"cv_{primary}_mean"]
        cv_txt = f"{cv:.3f} +/- {r[f'cv_{primary}_std']:.3f}" if pd.notna(cv) else "-"
        rows.append([pretty(r["model"]), f"{r['accuracy']:.3f}", f"{r['precision']:.3f}", f"{r['recall']:.3f}",
                     f"{r['f1']:.3f}", f"{r['roc_auc']:.3f}", cv_txt])
    t = Table(rows, hAlign="LEFT", colWidths=[3.6 * cm, 2 * cm, 2 * cm, 2 * cm, 1.8 * cm, 2 * cm, 3.4 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), navy), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, -1), font), ("FONTNAME", (0, 0), (-1, 0), font_bold), ("FONTNAME", (0, 1), (-1, 1), font_bold),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6fb")]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#d6d6d6")),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story += [t, Paragraph("Test-set scores. The best model (first row) is chosen by "
                           f"{primary.upper()}. Failure = positive class.", small), Spacer(1, 6)]
    story += img("metric_comparison", max_h=7.5 * cm, width=page_w * 0.8)
    story += img("confusion_matrices", max_h=7.5 * cm)
    story += img("roc_pr_curves", max_h=7 * cm)

    # section 4: which sensors matter
    story.append(CondPageBreak(9 * cm))
    story.append(Paragraph("4. Which sensors matter most", h2))
    story.append(Paragraph(
        "Permutation importance shuffles one sensor at a time and measures how much the test score falls. "
        "A large drop means the model leans on that sensor.", body))
    if "feature_importance_permutation" not in plots:
        story.append(Paragraph("(The importance chart is switched off in plots.include. "
                               "The numbers are saved in feature_importance.csv.)", small))
    story += img("feature_importance_permutation", max_h=8 * cm, width=page_w * 0.85)

    # section 5: wrap-up
    story.append(CondPageBreak(7 * cm))
    story.append(Paragraph("5. Key findings and limits", h2))
    story.append(bullets(build_findings(ctx)[2:]))

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm, title=cfg["output"]["report_title"],
                            author=cfg["output"]["author"] or "predmaint")
    doc.build(story)


def write_reports(ctx):
    out = Path(ctx["out_dir"])
    paths = {}
    ctx["table"].to_csv(out / "model_comparison.csv", index=False)
    paths["csv"] = out / "model_comparison.csv"
    write_markdown(ctx, out / "model_comparison.md")
    paths["markdown"] = out / "model_comparison.md"
    if ctx["cfg"]["output"]["generate_pdf"]:
        write_pdf(ctx, out / "report.pdf")
        paths["pdf"] = out / "report.pdf"
    log("Reports written: " + ", ".join(p.name for p in paths.values()))
    return paths
