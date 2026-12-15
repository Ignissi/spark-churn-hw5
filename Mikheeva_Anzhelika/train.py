#!/usr/bin/env python3
"""python train.py --train data/train.parquet --out model/"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession, functions as F
from sklearn.metrics import average_precision_score, roc_auc_score

from fe import apply_fe, CATEGORICAL, NUMERIC, LEAKS

SEED, FOLDS, PARTS = 42, 3, 4
DEPTHS, ITERATIONS = [3, 5], 20


def describe(raw, spark, data_dir, baseline):
    """В основной версии объединяю счётчики и частоты в одну агрегацию."""
    empty = lambda c: F.coalesce(F.trim(c), F.lit("")) == ""
    if baseline:
        n = raw.count()
        missing = raw.filter(empty("TotalCharges")).count()
        blank = raw.filter(empty("TenureLabel")).count()
        rate = raw.agg(F.avg("Churn")).first()[0]
        top, freq = raw.groupBy("ContractType").count().orderBy(
            F.desc("count"), "ContractType").first()
    else:
        rows = raw.groupBy("ContractType").agg(
            F.count("*").alias("n"), F.sum("Churn").alias("positive"),
            F.sum(empty("TotalCharges").cast("int")).alias("missing"),
            F.sum(empty("TenureLabel").cast("int")).alias("blank"),
        ).collect()
        n = sum(r.n for r in rows)
        rate = sum(r.positive for r in rows) / n
        missing = sum(r.missing for r in rows)
        blank = sum(r.blank for r in rows)
        leader = min(rows, key=lambda r: (-r.n, r.ContractType))
        top, freq = leader.ContractType, leader.n
    test = data_dir / "holdout.parquet"
    return dict(n_train=n, n_holdout=spark.read.parquet(str(test)).count() if test.exists() else None,
                n_missing_total_charges=missing, n_tenure_label_empty=blank,
                churn_rate=round(rate, 4), top_contract_category=top,
                top_contract_share=round(freq / n, 4), leaky_columns_dropped=list(LEAKS))


class BalancedGBT(GBTClassifier):
    """Веса зависят только от обучающей части текущего фолда."""

    def _fit(self, dataset):
        p = dataset.agg(F.avg("Churn")).first()[0]
        if p is None or not 0 < p < 1:
            raise ValueError("Для обучения нужны оба класса Churn.")
        weight = F.when(F.col("Churn") == 1, 0.5 / p).otherwise(0.5 / (1 - p))
        # Возвращается стандартный GBTClassificationModel, без Python-стадий.
        return super()._fit(dataset.withColumn(self.getWeightCol(), weight))


def make_pipeline(extra=()):
    idx = [c + "_idx" for c in CATEGORICAL]
    hot = [c + "_ohe" for c in CATEGORICAL]
    indexer = StringIndexer(inputCols=CATEGORICAL, outputCols=idx,
                            stringOrderType="alphabetAsc", handleInvalid="keep")
    encoder = OneHotEncoder(inputCols=idx, outputCols=hot, dropLast=False,
                            handleInvalid="keep")
    assembler = VectorAssembler(inputCols=NUMERIC + hot + list(extra), outputCol="features")
    gbt = BalancedGBT(labelCol="Churn", weightCol="class_weight", seed=SEED,
                      maxIter=ITERATIONS, maxDepth=DEPTHS[0], maxBins=32,
                      stepSize=0.1, minInstancesPerNode=50, subsamplingRate=1.0)
    return Pipeline(stages=[indexer, encoder, assembler, gbt]), gbt


def scores(rows):
    y, prob = zip(*rows)
    if set(y) != {0, 1} or None in prob:
        raise ValueError("Для оценки нужны прогнозы и метки двух классов.")
    return {"pr_auc": float(average_precision_score(y, prob)),
            "roc_auc": float(roc_auc_score(y, prob))}


def eval_on(spark, model, data_dir, name):
    """При наличии разметки использую те же метрики, что и в исходном шаблоне."""
    data = data_dir / f"{name}.parquet"
    labels = data_dir / f"{name}_labels.parquet"
    if not (data.exists() and labels.exists()):
        print(f"{name}: нет пары данных и меток, оценка недоступна.")
        return {"pr_auc": None, "roc_auc": None}
    pred = model.transform(apply_fe(spark.read.parquet(str(data)))).select(
        "id", vector_to_array("probability")[1].alias("score"))
    truth = spark.read.parquet(str(labels)).select("id", "Churn")
    return paired_scores(pred, truth, name)


def paired_scores(pred, truth, name):
    """Проверяю полноту пары: пропуск, повтор или несовпадение id — ошибка."""
    rows = pred.join(truth, "id", "full").select("id", "Churn", "score").collect()
    if not rows or len({r.id for r in rows}) != len(rows) or any(r.id is None for r in rows):
        raise ValueError(f"{name}: ключи должны быть уникальными и непустыми.")
    return scores([(r.Churn, r.score) for r in rows])


def last_shuffle(sc):
    """Байты записи последней завершённой стадии по REST API Spark UI."""
    if not sc.uiWebUrl:
        return None
    url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/stages?status=COMPLETE"
    try:
        with build_opener(ProxyHandler({})).open(url, timeout=5) as response:
            s = max(json.load(response), key=lambda stage: (stage["completionTime"], stage["stageId"]))
        print(f"Spark UI: stage {s['stageId']}, shuffle write {s['shuffleWriteBytes']} B")
        return int(s["shuffleWriteBytes"])
    except (OSError, KeyError, ValueError) as e:
        print(f"Spark UI недоступен: {e}")
        return None

def diagnostics(spark, raw, directory):
    """Отдельный контрольный эксперимент. Итоговую модель и metrics.json не меняю."""
    delta = F.col("AvgMonthlyCharge") - F.col("MonthlyFee")
    flag = F.col("SupportInteractions").isNotNull().cast("int")
    shifted = spark.read.parquet(str(directory / "holdout_shifted.parquet"))
    holdout = spark.read.parquet(str(directory / "holdout.parquet"))
    for name, frame in [("train", raw), ("holdout", holdout), ("shifted", shifted)]:
        print(name)
        frame.agg(F.count("*").alias("n"), F.avg("MonthlyFee").alias("fee"),
                  F.sum((F.trim("TotalCharges") == "").cast("int")).alias("empty_sum"),
                  F.sum((F.trim("TenureLabel") == "").cast("int")).alias("empty_tenure"),
                  F.sum(flag).alias("with_reason"), F.avg(delta).alias("delta")).show()
        for col in CATEGORICAL:
            frame.groupBy(col).count().orderBy(F.desc("count")).show()
    raw.groupBy("Churn").agg(F.count("*"), F.sum(flag), F.avg(delta)).show()
    print("Контрольный показатель по разности платежей:",
          scores(raw.select("Churn", delta).collect()))
    # Только в эксперименте сохраняю копии двух подозрительных полей.
    test = F.pmod(F.xxhash64("id", F.lit(SEED)), F.lit(5)) == 0
    base = (apply_fe(raw.withColumn("reason_flag", flag)
                     .withColumn("suspect_fee", F.col("AvgMonthlyCharge")))
            .select("id", "Churn", *CATEGORICAL, *NUMERIC, "reason_flag", "suspect_fee")
            .repartition(PARTS, "id").sortWithinPartitions("id").cache())
    valid = base.filter(test)
    print("Внутренний контроль:", valid.agg(F.count("*"), F.avg("Churn")).first())
    # На тех же клиентах проверяю сбой двух полей. Беру пары (флаг, разность)
    # из shifted по хешу, без связи по id и без использования ответов shifted.
    n = shifted.count()
    samples = shifted.select(F.col("id").alias("sample"), flag.alias("reason_flag"),
                             delta.alias("diff"))
    stress = (valid.drop("reason_flag", "suspect_fee")
              .withColumn("sample", F.pmod(F.xxhash64("id", F.lit(73)), F.lit(n)))
              .join(F.broadcast(samples), "sample")
              .withColumn("suspect_fee", F.col("MonthlyFee") + F.col("diff")))
    # При наличии закрытой разметки эта же пара моделей даёт и внешнюю оценку.
    for extra in [[], ["reason_flag", "suspect_fee"]]:
        pipeline, _ = make_pipeline(extra)
        fitted = pipeline.fit(base.filter(~test))
        for label, frame in [("исходный", valid), ("замена двух полей", stress)]:
            rows = fitted.transform(frame).select("Churn", vector_to_array("probability")[1]).collect()
            print(extra, label, len(rows), scores(rows), flush=True)
        for name, ext in [("holdout", holdout), ("holdout_shifted", shifted)]:
            if extra:
                ext = ext.withColumn("reason_flag", flag).withColumn(
                    "suspect_fee", F.col("AvgMonthlyCharge"))
            values = fitted.transform(apply_fe(ext)).select(
                "id", vector_to_array("probability")[1].alias("score"))
            path = directory / f"{name}_labels.parquet"
            if path.exists():
                truth = spark.read.parquet(str(path)).select("id", "Churn")
                print(extra, name, paired_scores(values, truth, name))
            else:
                print(extra, name, "без меток:", values.agg(
                    F.avg("score").alias("mean_score"),
                    F.avg((F.col("score") > 0.5).cast("double")).alias("share_positive")).first())
    base.unpersist()

def main():
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out")
    mode.add_argument("--diagnostics", action="store_true", help="отдельная проверка утечек")
    parser.add_argument("--baseline", action="store_true", help="контрольный замер до оптимизации")
    parser.add_argument("--ui-seconds", type=int, default=0, help="время на осмотр UI после расчёта")
    args = parser.parse_args()
    train_path = Path(args.train).resolve()
    data_dir = train_path.parent
    metrics_path = Path(__file__).with_name("metrics.json")
    t0 = time.perf_counter()
    spark = (SparkSession.builder.master("local[4]").appName("Churn | Mikheeva | 3-fold CV")
             .config("spark.driver.memory", "3g")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.ui.retainedJobs", "1500")
             .config("spark.ui.retainedStages", "3000")
             .config("spark.sql.shuffle.partitions", 200 if args.baseline else PARTS)
             .config("spark.sql.adaptive.enabled", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    try:
        print("[1/5] Чтение данных. Spark UI:", spark.sparkContext.uiWebUrl, flush=True)
        raw = spark.read.parquet(str(train_path))
        if args.diagnostics:
            diagnostics(spark, raw, data_dir)
            return
        out = Path(args.out).resolve()
        df = (apply_fe(raw).select("id", "Churn", *CATEGORICAL, *NUMERIC)
              .repartition(PARTS, "id").sortWithinPartitions("id"))
        if not args.baseline:
            df.cache()
        print("[2/5] Описательная статистика", flush=True)
        data = describe(raw, spark, data_dir, args.baseline)
        print(data, flush=True)
        print("[3/5] Конвейер и сетка глубин", flush=True)
        pipe, gbt = make_pipeline()
        grid = ParamGridBuilder().addGrid(gbt.maxDepth, DEPTHS).build()
        evaluator = BinaryClassificationEvaluator(labelCol="Churn", rawPredictionCol="probability",
                                                   metricName="areaUnderPR", numBins=0)
        cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid, evaluator=evaluator,
                            numFolds=FOLDS, seed=SEED, parallelism=1 if args.baseline else 2)
        print("[4/5] Кросс-валидация и итоговая модель", flush=True)
        t1 = time.perf_counter()
        cv_model = cv.fit(df)
        print(f"CV + refit: {time.perf_counter() - t1:.2f} с", flush=True)
        print("Глубина, среднее, σ:", list(zip(DEPTHS, cv_model.avgMetrics, cv_model.stdMetrics)))
        best = cv_model.bestModel
        tree = best.stages[-1]
        df.unpersist()
        best.write().overwrite().save(str(out))

        print("[5/5] Проверка разметки и сохранение метрик", flush=True)
        metrics = {"data": data,
                   "holdout": eval_on(spark, best, data_dir, "holdout"),
                   "shifted": eval_on(spark, best, data_dir, "holdout_shifted"),
                   "pipeline": {
                       "n_partitions_used": int(spark.conf.get("spark.sql.shuffle.partitions")),
                       "shuffle_write_bytes": last_shuffle(spark.sparkContext),
                       "cv_pr_auc_mean": float(max(cv_model.avgMetrics)),
                       "cv_num_folds": FOLDS,
                       "final_maxDepth": tree.getMaxDepth(),
                       "final_maxIter": tree.getMaxIter(),
                   }}
        metrics["pipeline"]["runtime_seconds"] = round(time.perf_counter() - t0, 1)
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(metrics["pipeline"], flush=True)
        if args.ui_seconds > 0:
            print("Осмотр Spark UI:", spark.sparkContext.uiWebUrl, flush=True)
            time.sleep(args.ui_seconds)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
