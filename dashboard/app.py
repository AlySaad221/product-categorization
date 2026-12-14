"""Interactive dashboard:  python -m streamlit run dashboard/app.py"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predictor import Predictor  # noqa: E402

OUT = Path(os.environ.get("OUTPUT_DIR", ROOT / "outputs"))
st.set_page_config(page_title="Amazon Product Categorization", page_icon="🛒", layout="wide")
st.title("🛒 Amazon Product Categorization")
st.caption("Predicting product categories from titles. Data processed with Apache Spark (PySpark); "
           "source: Kaggle, Amazon Products Dataset 2023 by asaniczka.")

if not (OUT / "summary.json").exists():
    st.warning("No results yet. Run `python run_pipeline.py` first, then refresh this page.")
    st.stop()


@st.cache_data
def load_tables(folder, stamp):
    names = ["category_summary", "cube", "best_seller_comparison", "product_sample",
             "model_comparison", "per_category_metrics", "top_confusions", "test_examples"]
    return {n: pd.read_csv(Path(folder) / f"{n}.csv") for n in names}


@st.cache_resource
def load_predictor(folder, stamp):
    return Predictor(Path(folder))


stamp = (OUT / "summary.json").stat().st_mtime
summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
t = load_tables(str(OUT), stamp)
if summary["quick_run"]:
    st.info("These results come from a --quick trial run. Run the full pipeline for final numbers.")

# ---------- Filters ----------
cube = t["cube"]
st.sidebar.header("Filters")
st.sidebar.caption("Apply to the Overview, Analysis and Products tabs. Empty means all.")
f_cat = st.sidebar.multiselect("Category", sorted(cube.category.unique()))
f_price = st.sidebar.multiselect("Price band", sorted(cube.price_band.unique()))
f_rating = st.sidebar.multiselect("Rating band", sorted(cube.rating_band.unique()))
f_best = st.sidebar.radio("Best seller", ["All", "Best sellers only", "Not best sellers"])
top_n = st.sidebar.slider("Categories shown in charts", 5, 30, 15)

view = cube
for column, chosen in (("category", f_cat), ("price_band", f_price), ("rating_band", f_rating)):
    if chosen:
        view = view[view[column].isin(chosen)]
if f_best != "All":
    view = view[view.is_best_seller == (f_best == "Best sellers only")]

tabs = st.tabs(["📊 Overview", "🔎 Analysis", "📦 Products", "🤖 Model Results",
                "✨ Try the Classifier"])


def ratio(a, b):
    return a / b if b else float("nan")


def money(x):
    return "N/A" if pd.isna(x) else f"${x:,.2f}"


grouped = view.groupby("category", as_index=False).sum(numeric_only=True)
grouped["avg_price"] = grouped.price_sum / grouped.price_count.where(grouped.price_count > 0)
grouped["avg_stars"] = grouped.stars_sum / grouped.stars_count.where(grouped.stars_count > 0)


def bar(column, title, label):
    data = grouped.dropna(subset=[column]).nlargest(top_n, column).sort_values(column)
    fig = px.bar(data, x=column, y="category", orientation="h", title=title,
                 labels={column: label, "category": ""})
    fig.update_layout(height=max(400, 24 * len(data)))
    st.plotly_chart(fig, key=column)


with tabs[0]:
    if view.empty:
        st.warning("No products match these filters.")
    else:
        c = st.columns(5)
        c[0].metric("Products", f"{int(view.products.sum()):,}")
        c[1].metric("Categories", f"{view.category.nunique():,}")
        c[2].metric("Average price", money(ratio(view.price_sum.sum(), view.price_count.sum())))
        stars = ratio(view.stars_sum.sum(), view.stars_count.sum())
        c[3].metric("Average rating", "N/A" if pd.isna(stars) else f"{stars:.2f} ⭐")
        c[4].metric("Bought last month", f"{int(view.bought_sum.sum()):,}")
        bar("products", "Top categories by number of products", "Products")
        left, right = st.columns(2)
        for area, column, title in ((left, "price_band", "Price distribution"),
                                    (right, "rating_band", "Rating distribution")):
            data = view.groupby(column, as_index=False).products.sum()
            area.plotly_chart(px.bar(data, x=column, y="products", title=title), key=title)
    st.subheader("Key findings (full dataset, not filtered)")
    for line in json.loads((OUT / "findings.json").read_text(encoding="utf-8")):
        st.markdown(f"- {line}")

with tabs[1]:
    if view.empty:
        st.warning("No products match these filters.")
    else:
        bar("bought_sum", "Categories by purchases last month", "Purchases")
        left, right = st.columns(2)
        with left:
            bar("avg_price", "Categories by average price", "Average price ($)")
        with right:
            bar("avg_stars", "Categories by average rating", "Average rating")
    st.subheader("Best sellers vs other products (full dataset)")
    st.dataframe(t["best_seller_comparison"], hide_index=True)
    st.subheader("Correlation between numeric features (full dataset)")
    corr = pd.DataFrame(summary["correlations"]).set_index("feature").astype(float)
    st.plotly_chart(px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                              color_continuous_scale="RdBu_r"), key="corr")
    st.subheader("Data quality (raw file)")
    st.dataframe(pd.DataFrame(summary["missing_values"].items(),
                              columns=["column", "missing_or_empty"]), hide_index=True)

with tabs[2]:
    st.caption("A sample: up to 40 most-purchased products per category.")
    sample = t["product_sample"]
    price_bands = pd.cut(sample.price, [0, 10, 25, 50, 100, 500, float("inf")], right=False,
                         labels=["1) < $10", "2) $10-25", "3) $25-50", "4) $50-100",
                                 "5) $100-500", "6) $500+"]).astype(object).fillna("Unknown")
    rating_bands = pd.cut(sample.stars, [0, 3, 3.5, 4, 4.5, 5.01], right=False,
                          labels=["1) < 3.0", "2) 3.0-3.4", "3) 3.5-3.9", "4) 4.0-4.4",
                                  "5) 4.5-5.0"]).astype(object).fillna("Unrated")
    keep = pd.Series(True, index=sample.index)
    if f_cat:
        keep &= sample.category.isin(f_cat)
    if f_price:
        keep &= price_bands.isin(f_price)
    if f_rating:
        keep &= rating_bands.isin(f_rating)
    if f_best != "All":
        keep &= sample.is_best_seller == (f_best == "Best sellers only")
    query = st.text_input("Search in titles")
    if query:
        keep &= sample.title.str.contains(query, case=False, regex=False, na=False)
    st.write(f"{int(keep.sum()):,} products")
    st.dataframe(sample[keep], hide_index=True,
                 column_config={"productURL": st.column_config.LinkColumn("Link")})

with tabs[3]:
    m, test = summary["model"], summary["model"]["test"]
    st.subheader(f"Selected model: {m['best_model']}")
    c = st.columns(5)
    c[0].metric("Test accuracy", f"{test['accuracy']:.1%}")
    c[1].metric("Macro F1", f"{test['macro_f1']:.1%}")
    c[2].metric("Weighted F1", f"{test['weighted_f1']:.1%}")
    c[3].metric("Top-3 accuracy (sample)", f"{test['top3_accuracy_on_sample']:.1%}")
    c[4].metric("Majority baseline", f"{test['baseline_accuracy']:.1%}")
    st.caption(f"{m['categories_modelled']} categories, capped at {m['max_per_category']} unique "
               f"titles each. Split sizes: {m['split_sizes']}")
    comparison = t["model_comparison"]
    st.plotly_chart(px.bar(comparison, x="model", y=["val_accuracy", "val_macro_f1"],
                           barmode="group", title="Model comparison (validation set)"), key="cmp")
    st.dataframe(comparison, hide_index=True)
    st.subheader("Performance per category (test set)")
    chosen = st.multiselect("Choose categories (empty = all)",
                            sorted(t["per_category_metrics"].category))
    per = t["per_category_metrics"]
    st.dataframe(per[per.category.isin(chosen)] if chosen else per, hide_index=True)
    st.subheader("Most common mistakes")
    st.dataframe(t["top_confusions"], hide_index=True)
    st.subheader("Example test predictions")
    wrong_only = st.checkbox("Show wrong predictions only")
    ex = t["test_examples"]
    st.dataframe(ex[~ex.correct] if wrong_only else ex, hide_index=True)

with tabs[4]:
    predictor = load_predictor(str(OUT), stamp)
    title = st.text_input("Product title (in English)",
                          placeholder="e.g. Wireless Bluetooth headphones with noise cancelling")
    if title.strip():
        results = predictor.top_k(title)
        if not results:
            st.warning("None of these words are known to the model. Try a more detailed English title.")
        else:
            st.success(f"Predicted category: **{results[0][0]}**")
            data = pd.DataFrame(results, columns=["category", "score"]).iloc[::-1]
            st.plotly_chart(px.bar(data, x="score", y="category", orientation="h",
                                   title="Top predictions (relative model score)",
                                   range_x=[0, 1]), key="pred")
            st.caption("Scores are not calibrated probabilities. Recognised words: "
                       + ", ".join(predictor.known_tokens(title)))
