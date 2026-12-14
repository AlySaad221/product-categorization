"""Exploratory Data Analysis with Spark DataFrames and Spark SQL."""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def category_summary(spark: SparkSession, df: DataFrame):
    df.createOrReplaceTempView("products")
    return spark.sql("""
        SELECT category,
               COUNT(*)                                         AS products,
               ROUND(AVG(price), 2)                             AS avg_price,
               ROUND(percentile_approx(price, 0.5), 2)          AS median_price,
               ROUND(AVG(stars), 3)                             AS avg_stars,
               SUM(reviews)                                     AS total_reviews,
               SUM(bought_last_month)                           AS bought_last_month,
               ROUND(100 * AVG(CAST(is_best_seller AS INT)), 3) AS best_seller_pct
        FROM products
        GROUP BY category
        ORDER BY products DESC
    """).toPandas()


def cube(df: DataFrame):
    """Small pre-aggregated table so the dashboard can filter ALL products quickly."""
    return (df.groupBy("category", "price_band", "rating_band", "is_best_seller")
            .agg(F.count(F.lit(1)).alias("products"),
                 F.sum("price").alias("price_sum"), F.count("price").alias("price_count"),
                 F.sum("stars").alias("stars_sum"), F.count("stars").alias("stars_count"),
                 F.sum("reviews").alias("reviews_sum"),
                 F.sum("bought_last_month").alias("bought_sum"))
            .toPandas())


def best_seller_comparison(df: DataFrame):
    return (df.groupBy("is_best_seller")
            .agg(F.count(F.lit(1)).alias("products"),
                 F.round(F.avg("price"), 2).alias("avg_price"),
                 F.round(F.avg("stars"), 3).alias("avg_stars"),
                 F.round(F.avg("bought_last_month"), 1).alias("avg_bought_last_month"))
            .toPandas())


def correlations(df: DataFrame):
    cols = ["price", "stars", "reviews", "bought_last_month"]
    rows = []
    for a in cols:
        row = {"feature": a}
        for b in cols:
            if a == b:
                row[b] = 1.0
            else:
                value = df.select(a, b).dropna().stat.corr(a, b)
                row[b] = None if value is None or value != value else round(value, 4)
        rows.append(row)
    return rows


def product_sample(df: DataFrame, per_category: int = 40):
    """Most-purchased products of each category (window function) for the explorer table."""
    w = Window.partitionBy("category").orderBy(F.desc("bought_last_month"),
                                               F.desc("reviews"), "asin")
    return (df.withColumn("rank", F.row_number().over(w))
            .filter(F.col("rank") <= per_category)
            .select("category", "title", "price", "stars", "reviews",
                    "bought_last_month", "is_best_seller", "productURL")
            .toPandas())
