"""Product categorization from the title text using Spark MLlib."""
import json
import time

import numpy as np
import pandas as pd
from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.feature import (IDF, CountVectorizer, RegexTokenizer,
                                StopWordsRemover, StringIndexer)
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from . import config
from .predictor import Predictor


def build_model_data(df: DataFrame, max_per_cat: int, min_per_cat: int):
    """One row per unique title (avoids train/test leakage), balanced by a per-category cap."""
    by_title = Window.partitionBy("title_key").orderBy("asin")
    unique = (df.withColumn("title_key", F.lower("title"))
              .withColumn("n", F.row_number().over(by_title))
              .filter("n = 1")
              .select("asin", "title", "category"))
    by_cat = Window.partitionBy("category").orderBy(F.xxhash64("asin", F.lit(config.SEED)), "asin")
    ranked = (unique.withColumn("rank", F.row_number().over(by_cat))
              .withColumn("total", F.count(F.lit(1)).over(Window.partitionBy("category"))))
    return ranked.filter((F.col("total") >= min_per_cat) & (F.col("rank") <= max_per_cat))


def split_data(data: DataFrame):
    """Stratified 70 / 15 / 15 split: every category is split with the same ratios."""
    w = Window.partitionBy("category").orderBy(F.xxhash64("asin", F.lit(config.SEED + 1)), "asin")
    marked = data.withColumn("pos", F.percent_rank().over(w))
    marked = marked.withColumn("split", F.when(F.col("pos") < 0.70, "train")
                               .when(F.col("pos") < 0.85, "val").otherwise("test"))
    marked = marked.select("asin", "title", "category", "split").persist(StorageLevel.MEMORY_AND_DISK)
    return [marked.filter(F.col("split") == s) for s in ("train", "val", "test")]


def confusion(predictions: DataFrame) -> pd.DataFrame:
    return predictions.groupBy("label", "prediction").count().toPandas()


def metrics_from_confusion(cm: pd.DataFrame, n_labels: int):
    m = np.zeros((n_labels, n_labels))
    for r in cm.itertuples(index=False):
        m[int(r.label), int(r.prediction)] = r[2]
    tp, support, predicted = np.diag(m), m.sum(1), m.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros(n_labels), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(n_labels), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(n_labels), where=denom > 0)
    present = support > 0
    weights = support / support.sum()
    summary = {"accuracy": float(tp.sum() / m.sum()),
               "weighted_precision": float((precision * weights).sum()),
               "weighted_recall": float((recall * weights).sum()),
               "weighted_f1": float((f1 * weights).sum()),
               "macro_f1": float(f1[present].mean())}
    return summary, precision, recall, f1, support, m


def train_and_evaluate(df, out_dir, max_per_cat, min_per_cat, use_lr, log):
    data = build_model_data(df, max_per_cat, min_per_cat)
    train, val, test = split_data(data)
    sizes = {"train": train.count(), "validation": val.count(), "test": test.count()}
    log(f"Split sizes: {sizes}")

    # Feature pipeline is fitted on TRAIN only
    features = Pipeline(stages=[
        StringIndexer(inputCol="category", outputCol="label", handleInvalid="skip"),
        RegexTokenizer(inputCol="title", outputCol="tokens", pattern="[^a-z0-9]+",
                       minTokenLength=2, toLowercase=True),
        StopWordsRemover(inputCol="tokens", outputCol="words"),
        CountVectorizer(inputCol="words", outputCol="tf", vocabSize=config.VOCAB_SIZE,
                        minDF=float(config.MIN_DOC_FREQ)),
        IDF(inputCol="tf", outputCol="features"),
    ]).fit(train)

    def prepare(frame):
        out = features.transform(frame).select("title", "category", "label", "features")
        return out.persist(StorageLevel.MEMORY_AND_DISK)

    train_f, val_f, test_f = prepare(train), prepare(val), prepare(test)
    labels = list(features.stages[0].labels)
    n = len(labels)
    if n < 2:
        raise ValueError("Need at least 2 categories to train a classifier.")

    candidates = [(f"Naive Bayes (smoothing={s})", "Naive Bayes",
                   NaiveBayes(smoothing=s, modelType="multinomial")) for s in config.NB_SMOOTHING]
    if use_lr:
        candidates.append(("Logistic Regression", "Logistic Regression",
                           LogisticRegression(maxIter=config.LR_MAX_ITER,
                                              regParam=config.LR_REG_PARAM,
                                              family="multinomial")))
    results, best = [], None
    for name, family, estimator in candidates:
        log(f"Training {name} ...")
        start = time.time()
        model = estimator.fit(train_f)
        seconds = time.time() - start
        score, *_ = metrics_from_confusion(confusion(model.transform(val_f)), n)
        log(f"  validation accuracy={score['accuracy']:.4f}  macro F1={score['macro_f1']:.4f}")
        results.append({"model": name, "train_seconds": round(seconds, 1),
                        **{f"val_{k}": v for k, v in score.items()}})
        if best is None or score["macro_f1"] > best[0]:
            best = (score["macro_f1"], name, family, model)

    _, best_name, family, model = best
    log(f"Best model on validation: {best_name}. Evaluating on the test set ...")
    predictions = model.transform(test_f)
    summary, precision, recall, f1, support, matrix = metrics_from_confusion(confusion(predictions), n)

    # Baseline: always predict the most frequent training category
    majority = train_f.groupBy("label").count().orderBy(F.desc("count"), "label").first()["label"]
    summary["baseline_accuracy"] = float(support[int(majority)] / support.sum())

    per_class = pd.DataFrame({"category": labels, "precision": precision, "recall": recall,
                              "f1": f1, "test_products": support.astype(int)})
    per_class = per_class[per_class.test_products > 0].sort_values("f1", ascending=False)
    wrong = matrix.copy()
    np.fill_diagonal(wrong, 0)
    pairs = [{"actual": labels[i], "predicted": labels[j], "count": int(wrong[i, j]),
              "pct_of_actual": round(100 * wrong[i, j] / support[i], 1)}
             for i, j in zip(*np.nonzero(wrong))]
    confusions = pd.DataFrame(pairs, columns=["actual", "predicted", "count", "pct_of_actual"])
    confusions = confusions.sort_values("count", ascending=False).head(30)

    # Export the best model for the dashboard
    if family == "Naive Bayes":
        W, b = model.theta.toArray(), model.pi.toArray()
    else:
        W, b = model.coefficientMatrix.toArray(), model.interceptVector.toArray()
    np.savez_compressed(out_dir / "model.npz", W=W.astype("float32"), b=b,
                        idf=features.stages[4].idf.toArray())
    meta = {"model_name": best_name, "labels": labels,
            "vocabulary": list(features.stages[3].vocabulary),
            "stopwords": list(features.stages[2].getStopWords())}
    (out_dir / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    # Check the exported model matches Spark, and compute top-3 accuracy
    check = (predictions.select("title", "label", "prediction")
             .orderBy(F.xxhash64("title")).limit(3000).toPandas())
    predictor = Predictor(out_dir)
    agree = top3 = 0
    examples = []
    for row in check.itertuples(index=False):
        order = np.argsort(-predictor.scores(row.title))[:3]
        agree += int(order[0] == int(row.prediction))
        top3 += int(int(row.label) in order)
        if len(examples) < 100:
            examples.append({"title": row.title, "actual": labels[int(row.label)],
                             "predicted": labels[int(row.prediction)],
                             "correct": bool(row.label == row.prediction)})
    summary["top3_accuracy_on_sample"] = top3 / len(check)
    summary["export_agreement_with_spark"] = agree / len(check)
    summary["top3_sample_size"] = len(check)

    per_class.to_csv(out_dir / "per_category_metrics.csv", index=False)
    confusions.to_csv(out_dir / "top_confusions.csv", index=False)
    pd.DataFrame(examples).to_csv(out_dir / "test_examples.csv", index=False)
    pd.DataFrame(results).to_csv(out_dir / "model_comparison.csv", index=False)
    return {"best_model": best_name, "categories_modelled": n, "split_sizes": sizes,
            "max_per_category": max_per_cat, "min_per_category": min_per_cat,
            "vocabulary_size": len(meta["vocabulary"]), "test": summary}
