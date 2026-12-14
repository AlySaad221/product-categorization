"""Run the whole project:  python run_pipeline.py
Options:  --download   download the dataset with kagglehub
          --quick      faster trial run (fewer rows, no Logistic Regression)
          --skip-lr    train Naive Bayes only
"""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from src import config

# Make Spark use the same Python as this script (important on Windows)
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def download(data_dir):
    import kagglehub
    log("Downloading dataset from Kaggle ...")
    folder = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in (config.PRODUCTS_FILE, config.CATEGORIES_FILE):
        shutil.copy(next(folder.rglob(name)), data_dir / name)


def main():
    parser = argparse.ArgumentParser(description="Amazon product categorization")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-lr", action="store_true")
    args = parser.parse_args()
    data_dir, out_dir = args.data_dir.resolve(), args.output_dir.resolve()

    needed = [data_dir / config.PRODUCTS_FILE, data_dir / config.CATEGORIES_FILE]
    if args.download and not all(p.exists() for p in needed):
        download(data_dir)
    absent = [p.name for p in needed if not p.exists()]
    if absent:
        sys.exit(f"Missing file(s) in {data_dir}: {', '.join(absent)}\n"
                 f"Download from {config.KAGGLE_URL} and put the CSV files there,\n"
                 "or run:  python run_pipeline.py --download")
    if not shutil.which("java") and not os.environ.get("JAVA_HOME"):
        sys.exit("Java was not found. Install JDK 17 (https://adoptium.net) and restart VS Code.")

    from pyspark import StorageLevel
    from pyspark.sql import SparkSession
    from src import data_prep, eda, modeling
    from src.reporting import make_deliverables

    spark = (SparkSession.builder.appName("ProductCategorization").master("local[*]")
             .config("spark.driver.memory", config.DRIVER_MEMORY)
             .config("spark.driver.maxResultSize", "1g")
             .config("spark.sql.shuffle.partitions", config.SHUFFLE_PARTITIONS)
             # return null (not an error) for e.g. correlation of a constant column
             .config("spark.sql.ansi.enabled", "false")
             .config("spark.driver.host", "127.0.0.1")
             .config("spark.driver.bindAddress", "127.0.0.1")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    # Write into a temporary folder so a failed run never leaves mixed results
    tmp = out_dir.with_name(out_dir.name + "_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        log("1/4 Loading raw data with Spark ...")
        products, categories = data_prep.load_raw(spark, data_dir)
        raw_rows, missing = data_prep.missing_report(products)
        log(f"Raw rows: {raw_rows:,}")

        log("2/4 Cleaning and preprocessing ...")
        df, stats = data_prep.clean(products, categories)
        df = df.persist(StorageLevel.MEMORY_AND_DISK)
        kpis = df.selectExpr("count(*) as products", "count(distinct category) as categories",
                             "avg(price) as avg_price", "avg(stars) as avg_stars",
                             "sum(bought_last_month) as bought_last_month",
                             "100 * avg(cast(is_best_seller as int)) as best_seller_pct"
                             ).first().asDict()
        if not kpis["products"]:
            raise ValueError("No rows left after cleaning. Check the CSV files.")
        log(f"Clean rows: {kpis['products']:,} in {kpis['categories']} categories")

        log("3/4 Exploratory Data Analysis ...")
        eda.category_summary(spark, df).to_csv(tmp / "category_summary.csv", index=False)
        eda.cube(df).to_csv(tmp / "cube.csv", index=False)
        eda.best_seller_comparison(df).to_csv(tmp / "best_seller_comparison.csv", index=False)
        eda.product_sample(df).to_csv(tmp / "product_sample.csv", index=False)
        correlation = eda.correlations(df)

        log("4/4 Machine Learning (Spark MLlib) ...")
        model_info = modeling.train_and_evaluate(
            df, tmp,
            max_per_cat=150 if args.quick else config.MAX_PER_CATEGORY,
            min_per_cat=config.MIN_PER_CATEGORY,
            use_lr=not (args.quick or args.skip_lr), log=log)

        summary = {"run_date": f"{datetime.now():%Y-%m-%d %H:%M}", "quick_run": args.quick,
                   "dataset_url": config.KAGGLE_URL, "spark_version": spark.version,
                   "raw_rows": raw_rows, "missing_values": missing, "cleaning": stats,
                   "kpis": kpis, "correlations": correlation, "model": model_info}
        (tmp / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        spark.stop()

    shutil.rmtree(out_dir, ignore_errors=True)
    tmp.rename(out_dir)
    log("Creating report and presentation ...")
    make_deliverables(out_dir)
    log(f"DONE. Results are in: {out_dir}")
    log("Now start the dashboard:  python -m streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
