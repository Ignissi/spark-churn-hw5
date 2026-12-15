#!/usr/bin/env python3
"""python predict.py --model model/ --input data/holdout.parquet --out preds.parquet"""
from __future__ import annotations

import argparse

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Observation, SparkSession, functions as F

from fe import apply_fe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="каталог PipelineModel")
    parser.add_argument("--input", required=True, help="исходный Parquet")
    parser.add_argument("--out", required=True, help="каталог с прогнозами")
    args = parser.parse_args()
    spark = (SparkSession.builder.master("local[4]").appName("Churn | Mikheeva | prediction")
             .config("spark.sql.shuffle.partitions", 4)
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    try:
        model = PipelineModel.load(args.model)
        df = apply_fe(spark.read.parquet(args.input))
        # Вектор упорядочен по классу: [остался, ушёл].
        preds = model.transform(df).select(
            F.col("id").cast("int").alias("id"),
            F.col("prediction").cast("int").alias("prediction"),
            vector_to_array("probability")[1].cast("double").alias("probability"),
        )
        # Статистику получаю во время записи, без повторного вызова модели.
        obs = Observation("inference")
        (preds.observe(obs, F.count("*").alias("rows"), F.sum("prediction").alias("positive"),
                       F.avg("probability").alias("mean_score"))
         .write.mode("overwrite").parquet(args.out))
        print(f"[predict] {args.input} -> {args.out}: {obs.get}", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
