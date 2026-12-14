"""Data collection, inspection and cleaning with PySpark."""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from . import config

# CSV column order of the Kaggle file
PRODUCT_COLUMNS = ["asin", "title", "imgUrl", "productURL", "stars", "reviews",
                   "price", "listPrice", "category_id", "isBestSeller", "boughtInLastMonth"]


def _read_csv(spark: SparkSession, path) -> DataFrame:
    # Everything is read as text first, then cast explicitly in clean().
    return (spark.read
            .option("header", True)
            .option("quote", '"')
            .option("escape", '"')
            .option("multiLine", True)
            .option("encoding", "UTF-8")
            .csv(path.as_posix()))


def load_raw(spark, data_dir):
    products = _read_csv(spark, data_dir / config.PRODUCTS_FILE)
    categories = _read_csv(spark, data_dir / config.CATEGORIES_FILE)
    missing = set(PRODUCT_COLUMNS) - set(products.columns)
    if missing or not {"id", "category_name"} <= set(categories.columns):
        raise ValueError(f"Unexpected CSV columns. Missing in products: {sorted(missing)}. "
                         f"Categories columns: {categories.columns}")
    return products, categories


def missing_report(df: DataFrame):
    """Missing / empty values per column in the raw data."""
    exprs = [F.count(F.when(F.col(c).isNull() | (F.trim(F.col(c)) == ""), 1)).alias(c)
             for c in df.columns]
    row = df.agg(F.count(F.lit(1)).alias("__rows"), *exprs).first().asDict()
    total = row.pop("__rows")
    return total, row


def _num(name, dtype):
    # try_cast returns null for malformed text instead of failing (Spark 4 ANSI mode)
    return F.expr(f"try_cast(`{name}` as {dtype})")


def clean(products: DataFrame, categories: DataFrame):
    """Returns (clean_df, stats). Zero price/stars mean 'not available' and become null."""
    typed = products.select(
        F.trim("asin").alias("asin"),
        F.trim(F.regexp_replace("title", r"\s+", " ")).alias("title"),
        "productURL",
        _num("stars", "double").alias("stars"),
        _num("reviews", "bigint").alias("reviews"),
        _num("price", "double").alias("price"),
        _num("listPrice", "double").alias("list_price"),
        _num("category_id", "int").alias("category_id"),
        (F.lower(F.trim("isBestSeller")) == "true").alias("is_best_seller"),
        _num("boughtInLastMonth", "bigint").alias("bought_last_month"),
    )
    cats = categories.select(_num("id", "int").alias("category_id"),
                             F.trim("category_name").alias("category"))

    zero_price = typed.filter(F.col("price") <= 0).count()
    zero_stars = typed.filter(F.col("stars") <= 0).count()

    valid = (typed
             .withColumn("price", F.when(F.col("price") > 0, F.col("price")))
             .withColumn("list_price", F.when(F.col("list_price") > 0, F.col("list_price")))
             .withColumn("stars", F.when(F.col("stars").between(0.1, 5.0), F.col("stars")))
             .fillna({"reviews": 0, "bought_last_month": 0, "is_best_seller": False})
             .filter(F.col("asin").isNotNull() & F.col("title").isNotNull()
                     & (F.length("title") >= 5) & F.col("category_id").isNotNull()))
    n_valid = valid.count()
    unique = valid.dropDuplicates(["asin"])
    n_unique = unique.count()
    joined = unique.join(F.broadcast(cats), "category_id", "inner")

    joined = (joined
              .withColumn("price_band",
                          F.when(F.col("price").isNull(), "Unknown")
                           .when(F.col("price") < 10, "1) < $10")
                           .when(F.col("price") < 25, "2) $10-25")
                           .when(F.col("price") < 50, "3) $25-50")
                           .when(F.col("price") < 100, "4) $50-100")
                           .when(F.col("price") < 500, "5) $100-500")
                           .otherwise("6) $500+"))
              .withColumn("rating_band",
                          F.when(F.col("stars").isNull(), "Unrated")
                           .when(F.col("stars") < 3, "1) < 3.0")
                           .when(F.col("stars") < 3.5, "2) 3.0-3.4")
                           .when(F.col("stars") < 4, "3) 3.5-3.9")
                           .when(F.col("stars") < 4.5, "4) 4.0-4.4")
                           .otherwise("5) 4.5-5.0")))
    return joined, {"after_validation": n_valid, "after_dedup": n_unique,
                    "zero_price_set_null": zero_price, "zero_stars_set_null": zero_stars}
