"""Builds findings, charts, the Word report and the presentation from REAL run results."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.shared import Inches
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches as PInches
from pptx.util import Pt

TITLE = "Amazon Product Categorization"
DESCRIPTION = ("Predicting the category of an Amazon product from its title, "
               "using Apache Spark (PySpark) for data processing and Machine Learning.")


def load(out_dir):
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    tables = {n: pd.read_csv(out_dir / f"{n}.csv") for n in (
        "category_summary", "cube", "best_seller_comparison", "model_comparison",
        "per_category_metrics", "top_confusions")}
    return summary, tables


def findings(summary, t):
    cats, per = t["category_summary"], t["per_category_metrics"]
    test, out = summary["model"]["test"], []
    top = cats.iloc[0]
    out.append(f"Largest category: {top.category} ({int(top.products):,} products).")
    priced = cats.dropna(subset=["median_price"])
    if len(priced):
        r = priced.loc[priced.median_price.idxmax()]
        out.append(f"Highest median price: {r.category} (${r.median_price:,.2f}).")
    rated = cats.dropna(subset=["avg_stars"])
    if len(rated):
        r = rated.loc[rated.avg_stars.idxmax()]
        out.append(f"Highest average rating: {r.category} ({r.avg_stars:.2f} stars).")
    r = cats.loc[cats.bought_last_month.idxmax()]
    out.append(f"Most units bought last month (as reported by the dataset): {r.category}.")
    bs = t["best_seller_comparison"].set_index("is_best_seller")
    if {True, False} <= set(bs.index):
        out.append(f"Best sellers averaged {bs.loc[True].avg_bought_last_month:,.1f} purchases last "
                   f"month vs {bs.loc[False].avg_bought_last_month:,.1f} for other products.")
    out.append(f"{summary['model']['best_model']} reached {test['accuracy']:.1%} test accuracy and "
               f"{test['macro_f1']:.1%} macro F1 over {summary['model']['categories_modelled']} "
               f"categories (majority baseline accuracy: {test['baseline_accuracy']:.1%}).")
    best, worst = per.iloc[0], per.iloc[-1]
    out.append(f"Easiest category: {best.category} (F1 {best.f1:.2f}). "
               f"Hardest: {worst.category} (F1 {worst.f1:.2f}).")
    if len(t["top_confusions"]):
        c = t["top_confusions"].iloc[0]
        out.append(f"Most frequent confusion: '{c.actual}' predicted as '{c.predicted}' "
                   f"({int(c['count'])} test products).")
    return out


def _bar(frame, label, value, title, path):
    plt.figure(figsize=(9, 5))
    plt.barh(frame[label].astype(str)[::-1], frame[value][::-1], color="#2563eb")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def make_charts(summary, t, folder):
    folder.mkdir(exist_ok=True)
    cats, cube = t["category_summary"], t["cube"]
    charts = []

    def add(frame, label, value, title, name):
        _bar(frame, label, value, title, folder / name)
        charts.append((title, folder / name))

    add(cats.head(15), "category", "products", "Top 15 categories by number of products", "top_categories.png")
    add(cube.groupby("price_band", as_index=False).products.sum(),
        "price_band", "products", "Products by price band", "price_bands.png")
    add(cube.groupby("rating_band", as_index=False).products.sum(),
        "rating_band", "products", "Products by rating band", "rating_bands.png")
    add(cats.nlargest(15, "bought_last_month"), "category", "bought_last_month",
        "Top 15 categories by purchases last month", "top_bought.png")
    add(t["model_comparison"], "model", "val_macro_f1", "Validation macro F1 by model", "models.png")
    add(t["per_category_metrics"].tail(15), "category", "f1",
        "15 hardest categories (test F1)", "hardest.png")
    return charts


def sections(summary, t):
    m, test, c = summary["model"], summary["model"]["test"], summary["cleaning"]
    missing = ", ".join(f"{k}: {v:,}" for k, v in summary["missing_values"].items() if v) or "none"
    return [
        ("Problem", [
            "Online stores list a very large number of products, and assigning each one to a "
            "category by hand is slow and error-prone. The goal is to predict the category of a "
            "product automatically from its title (multi-class text classification)."]),
        ("Dataset", [
            f"Amazon Products Dataset 2023 by asaniczka on Kaggle: {summary['dataset_url']}",
            f"Raw rows: {summary['raw_rows']:,}. Files: amazon_products.csv and amazon_categories.csv."]),
        ("Preprocessing", [
            f"Missing/empty values in the raw products file: {missing}.",
            f"Zero prices set to null: {c['zero_price_set_null']:,}. "
            f"Zero ratings set to null: {c['zero_stars_set_null']:,}.",
            f"Rows after validation (ID, title, category): {c['after_validation']:,}; "
            f"after removing duplicate IDs: {c['after_dedup']:,}.",
            f"Rows after joining category names: {summary['kpis']['products']:,}."]),
        ("Methodology", [
            "For modelling, duplicate titles are removed to prevent data leakage.",
            f"Categories need at least {m['min_per_category']} unique titles; each is capped at "
            f"{m['max_per_category']} to limit imbalance and run on a laptop. The test results "
            "therefore describe this capped sample, not the original category distribution.",
            f"Stratified split: {m['split_sizes']['train']:,} train, "
            f"{m['split_sizes']['validation']:,} validation, {m['split_sizes']['test']:,} test.",
            f"Features: tokenization, stop-word removal, CountVectorizer "
            f"({m['vocabulary_size']:,} words) and TF-IDF, all fitted on the training set only.",
            "Models are compared by validation macro F1. Only the best one is evaluated on the test set."]),
        ("Apache Spark Usage", [
            f"PySpark {summary['spark_version']} in local mode.",
            "DataFrames: CSV loading, casting, filtering, deduplication and a broadcast join.",
            "Spark SQL: per-category aggregation. Window functions: ranking, sampling and the "
            "stratified split. Aggregations and correlations for EDA.",
            "Spark MLlib: StringIndexer, RegexTokenizer, StopWordsRemover, CountVectorizer, IDF "
            "and the classification models."]),
        ("Results", findings(summary, t) + [
            f"Test weighted precision {test['weighted_precision']:.1%}, weighted recall "
            f"{test['weighted_recall']:.1%}, weighted F1 {test['weighted_f1']:.1%}.",
            f"Top-3 accuracy on {test['top3_sample_size']:,} test titles: "
            f"{test['top3_accuracy_on_sample']:.1%}."]),
        ("Dashboard", [
            "Built with Streamlit and Plotly: KPIs, filters (category, price band, rating, best "
            "seller), EDA charts, a product explorer, model results and live category prediction."]),
        ("Conclusion and Limitations", [
            f"Using only the title, the selected model scored {test['accuracy']:.1%} accuracy "
            f"against a {test['baseline_accuracy']:.1%} majority baseline.",
            "Limitations: only the title is used; similar category names may overlap; the data is "
            "a 2023 snapshot; the models are bag-of-words and ignore word order.",
            "Future work: n-grams, more tuning, a hierarchy of categories, or text embeddings."]),
    ]


def make_report(summary, t, charts, path):
    doc = Document()
    doc.add_heading(TITLE, 0)
    doc.add_paragraph(DESCRIPTION)
    doc.add_paragraph("Team members: ______________________________")
    if summary["quick_run"]:
        doc.add_paragraph("NOTE: produced by a --quick trial run. Run the full pipeline before submitting.")
    for heading, lines in sections(summary, t):
        doc.add_heading(heading, 1)
        for line in lines:
            doc.add_paragraph(line, style="List Bullet")
        if heading == "Results":
            for title, image in charts:
                doc.add_paragraph(title).paragraph_format.keep_with_next = True
                doc.add_picture(str(image), width=Inches(6))
    doc.save(path)


def make_slides(summary, t, charts, path):
    prs = Presentation()
    prs.slide_width, prs.slide_height = PInches(13.333), PInches(7.5)

    def slide(title):
        s = prs.slides.add_slide(prs.slide_layouts[5])
        s.shapes.title.text = title
        box = s.shapes.title
        box.left, box.top, box.width, box.height = PInches(0.8), PInches(0.35), PInches(11.7), PInches(1.2)
        s.shapes.title.text_frame.paragraphs[0].font.size = Pt(34)
        s.shapes.title.text_frame.paragraphs[0].font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        return s

    def bullets(title, lines, size=20):
        s = slide(title)
        frame = s.shapes.add_textbox(PInches(0.8), PInches(1.8), PInches(11.7), PInches(5.2)).text_frame
        frame.word_wrap = True
        for i, line in enumerate(lines):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.text, p.font.size, p.space_after = "• " + line, Pt(size), Pt(10)

    bullets(TITLE, [DESCRIPTION, "Team members: ______________________"], 24)
    m, test = summary["model"], summary["model"]["test"]
    k = summary["kpis"]
    bullets("Problem & Dataset", [
        "Goal: classify products into categories from their titles",
        "Source: Kaggle, Amazon Products Dataset 2023 (asaniczka)",
        f"{summary['raw_rows']:,} raw rows, {k['products']:,} clean products, {k['categories']} categories"])
    bullets("Pipeline", [
        "Load CSV files with PySpark",
        "Clean: types, invalid values, duplicates, category join",
        "EDA with DataFrames, Spark SQL and window functions",
        "TF-IDF features, stratified train / validation / test split",
        "Compare models with Spark MLlib, then build the Streamlit dashboard"])
    for title, image in charts[:4]:
        slide(title).shapes.add_picture(str(image), PInches(1.9), PInches(1.7), height=PInches(5.3))
    bullets("Model Results", [
        f"Best model: {m['best_model']}",
        f"Test accuracy: {test['accuracy']:.1%}  (baseline {test['baseline_accuracy']:.1%})",
        f"Macro F1: {test['macro_f1']:.1%}   Weighted F1: {test['weighted_f1']:.1%}",
        f"Top-3 accuracy (sample): {test['top3_accuracy_on_sample']:.1%}",
        f"Categories modelled: {m['categories_modelled']}"], 24)
    for title, image in charts[4:]:
        slide(title).shapes.add_picture(str(image), PInches(1.9), PInches(1.7), height=PInches(5.3))
    bullets("Key Findings", findings(summary, t), 18)
    bullets("Live Demo", ["Dashboard: KPIs and filters", "Explore categories and products",
                          "Type a product title and get the predicted category"], 24)
    bullets("Conclusion", sections(summary, t)[-1][1], 22)
    prs.save(path)


def make_deliverables(out_dir):
    summary, tables = load(out_dir)
    charts = make_charts(summary, tables, out_dir / "charts")
    (out_dir / "findings.json").write_text(json.dumps(findings(summary, tables), indent=2),
                                           encoding="utf-8")
    suffix = "_QUICK_TRIAL" if summary["quick_run"] else ""
    make_report(summary, tables, charts, out_dir / f"Project_Report{suffix}.docx")
    make_slides(summary, tables, charts, out_dir / f"Presentation{suffix}.pptx")
