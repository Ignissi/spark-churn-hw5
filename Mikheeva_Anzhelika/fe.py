#!/usr/bin/env python3
"""Единая подготовка признаков для обучения и прогноза на новых клиентах."""
from __future__ import annotations

from pyspark.sql import DataFrame, functions as F

LEAKS = ("SupportInteractions", "AvgMonthlyCharge")
CATEGORICAL = ["ContractType", "PaymentMethod"]
NUMERIC = ["MonthlyFee", "tenure_months", "total_charges"]


def apply_fe(df: DataFrame) -> DataFrame:
    """Срок измеряю в месяцах. Разметка и статистика других клиентов не нужны."""
    df = df.drop(*LEAKS)
    text = F.lower(F.trim("TenureLabel"))
    # Проверяю строку целиком: например, в «2y 10m» нельзя потерять 2 года.
    years = r"^(\d+)\s*y(?:ears?)?(?:\s*(\d+)\s*m(?:onths?)?)?$"
    months = r"^(\d+)(?:\s*m(?:onths?)?)?$"
    y = F.regexp_extract(text, years, 1).try_cast("int")
    m = F.regexp_extract(text, years, 2).try_cast("int")
    only_m = F.regexp_extract(text, months, 1).try_cast("int")
    parsed = F.coalesce(12 * y + F.coalesce(m, F.lit(0)), only_m)

    fee = F.col("MonthlyFee")
    total = F.trim("TotalCharges").try_cast("double")
    # Реальный нулевой стаж сохраняю. При отсутствии обеих величин
    # использую середину шестилетнего диапазона, а не стаж нового клиента.
    recovered = F.when(fee > 0, F.round(total / fee).cast("int"))
    return (df.withColumn("tenure_months", F.coalesce(parsed, recovered, F.lit(36)))
            .withColumn("total_charges", F.coalesce(total, fee * F.col("tenure_months"))))
