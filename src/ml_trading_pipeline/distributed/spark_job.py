# Este archivo: trabajo de Apache Spark: ETL, features y etiquetas con los datos reales.
"""Procesamiento distribuido con Apache Spark (Requisito R4).

Job ETL + feature engineering + etiquetado triple barrera sobre el dataset
masivo de escenarios (≥1M registros, ≥70 MB). Todo se expresa con la API
DataFrame/SQL nativa (ejecución en la JVM, optimizador Catalyst y motor
Tungsten), sin UDFs Python:

* Particionamiento lógico por ``path_id`` (``Window.partitionBy``): cada
  escenario se procesa en paralelo en distintas tareas/executors.
* Ventanas móviles causales ``rowsBetween(-(n-1), 0)``: log-retornos, True
  Range, ATR(14/56), volatilidad realizada 24h, SMA 50/200, z-score, RSI de
  Cutler, ancho de Bollinger.
* Triple barrera vectorizada con ``lead()``: entrada en el Open siguiente con
  spread/slippage, TP = 1.5·ATR, SL = 1.0·ATR, horizonte H, empate intrabar a
  favor del SL y etiqueta = PnL NETO > 0 (comisión round-trip incluida) — la misma
  semántica que ``labeling.triple_barrier_kernel`` y ``execution.py``.
* Agregaciones para BI: calidad de datos por camino, estadísticas de
  etiquetas (distribución Monte Carlo de la tasa base), perfil intradía de
  volatilidad por sesión, resumen diario del camino real.

Nota de compatibilidad: con Python 3.13 los workers Python de PySpark 3.5
no arrancan en Windows; el diseño 100 % JVM evita esa dependencia y además es
el patrón recomendado de rendimiento (sin serialización Python↔JVM).
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import pandas as pd

SCHEMA = "path_id INT, timestamp STRING, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE"


@dataclass
class SparkJobConfig:
    horizon: int = 5
    tp_mult: float = 1.5
    sl_mult: float = 1.0
    atr_period: int = 56
    shuffle_partitions: int | None = None
    # Contrato de costes (idéntico a execution.ExecutionCosts por defecto).
    spread_pips: float = 0.8
    slippage_pips: float = 0.0
    commission_pips: float = 0.7  # comisión round-trip / valor del pip
    pip_size: float = 0.0001
    # ``path_id`` que son datos reales (el resto se etiqueta como bootstrap). En un panel 100 % real: todos.
    real_path_ids: tuple[int, ...] = (0,)


def spark_available() -> bool:
    try:
        import pyspark  # noqa: F401
    except Exception:
        return False
    from shutil import which

    return bool(os.environ.get("JAVA_HOME") or which("java"))


def get_spark(master: str = "local[*]", app: str = "eurusd-distributed-etl", shuffle_partitions: int | None = None):
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    from pyspark.sql import SparkSession

    cores = master[master.find("[") + 1:master.find("]")] if "[" in master else "1"
    n = os.cpu_count() if cores == "*" else int(cores)
    builder = (
        SparkSession.builder.master(master).appName(app)
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions or max(2, 2 * n)))
        .config("spark.default.parallelism", str(max(2, 2 * n)))
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "UTC")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _rolling(col: str, n: int, w_base):
    from pyspark.sql import functions as F

    w = w_base.rowsBetween(-(n - 1), 0)
    return F.when(F.count(col).over(w) >= n, F.avg(col).over(w))


def build_features(df, cfg: SparkJobConfig):
    """Features causales por camino con ventanas nativas."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    w = Window.partitionBy("path_id").orderBy("ts")
    df = df.withColumn("ts", F.to_timestamp("timestamp"))
    df = df.withColumn("prev_close", F.lag("close").over(w))
    df = df.withColumn("log_ret", F.log(F.col("close") / F.col("prev_close")))
    df = df.withColumn("tr", F.greatest(
        F.col("high") - F.col("low"),
        F.abs(F.col("high") - F.col("prev_close")),
        F.abs(F.col("low") - F.col("prev_close")),
    ))
    df = df.withColumn("atr_14", _rolling("tr", 14, w))
    df = df.withColumn("atr", _rolling("tr", cfg.atr_period, w))
    w24 = w.rowsBetween(-23, 0)
    df = df.withColumn("rv_24", F.when(F.count("log_ret").over(w24) >= 24, F.stddev("log_ret").over(w24)))
    df = df.withColumn("sma_50", _rolling("close", 50, w))
    df = df.withColumn("sma_200", _rolling("close", 200, w))
    w200 = w.rowsBetween(-199, 0)
    df = df.withColumn("z_200", (F.col("close") - F.col("sma_200")) / F.stddev("close").over(w200))
    df = df.withColumn("gain", F.greatest(F.col("close") - F.col("prev_close"), F.lit(0.0)))
    df = df.withColumn("loss", F.greatest(F.col("prev_close") - F.col("close"), F.lit(0.0)))
    df = df.withColumn("rsi_14", 100 - 100 / (1 + _rolling("gain", 14, w) / _rolling("loss", 14, w)))
    w80 = w.rowsBetween(-79, 0)
    df = df.withColumn("bb_width", 4 * F.stddev("close").over(w80) / _rolling("close", 80, w))
    df = df.withColumn("hour", F.hour("ts")).withColumn("dow", F.dayofweek("ts"))
    df = df.withColumn("session", F.when(F.col("hour") < 7, "Asia")
                       .when(F.col("hour") < 12, "Londres")
                       .when(F.col("hour") < 16, "Solape LDN-NY")
                       .when(F.col("hour") < 21, "Nueva York").otherwise("Cierre"))
    df = df.withColumn("range_pips", (F.col("high") - F.col("low")) * 1e4)
    return df


def label_triple_barrier(df, cfg: SparkJobConfig):
    """Triple barrera con ``lead`` (sin bucles): lado = signo del momentum 5."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    w = Window.partitionBy("path_id").orderBy("ts")
    H = cfg.horizon
    df = df.withColumn("side", F.when(F.col("close") >= F.lag("close", 5).over(w), 1).otherwise(-1))
    half = (cfg.spread_pips / 2.0 + cfg.slippage_pips) * cfg.pip_size
    df = df.withColumn("entry_raw", F.lead("open", 1).over(w))
    df = df.withColumn("entry", F.col("entry_raw") + F.col("side") * F.lit(half))  # relleno adverso
    df = df.withColumn("tp_px", F.col("entry") + F.col("side") * F.col("atr") * cfg.tp_mult)
    df = df.withColumn("sl_px", F.col("entry") - F.col("side") * F.col("atr") * cfg.sl_mult)
    for k in range(1, H + 1):
        hk, lk = F.lead("high", k).over(w), F.lead("low", k).over(w)
        df = df.withColumn(f"sl_{k}", F.when(F.col("side") == 1, lk <= F.col("sl_px")).otherwise(hk >= F.col("sl_px")))
        df = df.withColumn(f"tp_{k}", F.when(F.col("side") == 1, hk >= F.col("tp_px")).otherwise(lk <= F.col("tp_px")))
    df = df.withColumn("complete", F.lead("close", H).over(w).isNotNull() & F.col("atr").isNotNull() & (F.col("atr") > 0))
    raw_exit = F.lead("close", H).over(w)  # salida TIME: cierre de la última barra
    touch = F.lit("TIME")
    for k in range(H, 0, -1):  # se construye de adentro hacia afuera: gana el primer toque (SL antes que TP)
        raw_exit = F.when(F.col(f"sl_{k}"), F.col("sl_px")).when(F.col(f"tp_{k}"), F.col("tp_px")).otherwise(raw_exit)
        touch = F.when(F.col(f"sl_{k}"), "SL").when(F.col(f"tp_{k}"), "TP").otherwise(touch)
    exit_fill = raw_exit - F.col("side") * F.lit(half)
    net_pips = F.col("side") * (exit_fill - F.col("entry")) / F.lit(cfg.pip_size) - F.lit(cfg.commission_pips)
    df = df.withColumn("net_pips", F.when(F.col("complete"), net_pips))
    df = df.withColumn("label", F.when(F.col("complete"), (F.col("net_pips") > 0).cast("int")))
    df = df.withColumn("barrier", F.when(F.col("complete"), touch))
    return df.drop(*[f"sl_{k}" for k in range(1, H + 1)], *[f"tp_{k}" for k in range(1, H + 1)])


def run_job(spark, csv_path: str, cfg: SparkJobConfig | None = None, collect: bool = True) -> dict[str, Any]:
    """Ejecuta el job completo y devuelve agregados como pandas (driver)."""
    from pyspark.sql import functions as F

    cfg = cfg or SparkJobConfig()
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    raw = spark.read.csv(csv_path, header=True, schema=SCHEMA)
    n_rows = raw.count()
    timings["read_count_s"] = time.perf_counter() - t0

    t = time.perf_counter()
    feats = build_features(raw, cfg)
    labeled = label_triple_barrier(feats, cfg).cache()
    n_labeled = labeled.filter(F.col("label").isNotNull()).count()
    timings["features_labels_s"] = time.perf_counter() - t

    t = time.perf_counter()
    quality = raw.groupBy("path_id").agg(
        F.count("*").alias("rows"),
        F.sum(F.when(F.col("close").isNull(), 1).otherwise(0)).alias("null_close"),
        F.sum(F.when((F.col("high") < F.greatest("open", "close")) | (F.col("low") > F.least("open", "close")), 1)
              .otherwise(0)).alias("ohlc_violations"),
        F.countDistinct("timestamp").alias("unique_ts"),
        F.min("timestamp").alias("start"), F.max("timestamp").alias("end"),
    )
    label_stats = labeled.filter(F.col("label").isNotNull()).groupBy("path_id").agg(
        F.count("*").alias("events"), F.avg("label").alias("tp_rate"),
        F.avg(F.when(F.col("barrier") == "TIME", 1).otherwise(0)).alias("timeout_rate"),
        F.avg("rv_24").alias("mean_rv_24"), F.avg("atr").alias("mean_atr"),
    )
    session_profile = labeled.filter(F.col("rv_24").isNotNull()).groupBy(
        F.when(F.col("path_id").isin(list(cfg.real_path_ids)), "real").otherwise("bootstrap").alias("source"),
        "session", "hour").agg(
        F.avg("range_pips").alias("mean_range_pips"), F.expr("percentile_approx(range_pips, 0.5)").alias("median_range_pips"),
        F.avg(F.abs("log_ret")).alias("mean_abs_ret"), F.avg("label").alias("tp_rate"), F.count("*").alias("bars"),
    )
    daily_real = labeled.filter(F.col("path_id") == 0).groupBy(F.to_date("ts").alias("date")).agg(
        F.first("open", ignorenulls=True).alias("open"), F.max("high").alias("high"),
        F.min("low").alias("low"), F.last("close", ignorenulls=True).alias("close"),
        F.sum("volume").alias("volume"), F.stddev("log_ret").alias("intraday_vol"),
        F.avg("rsi_14").alias("rsi_14"), F.avg("z_200").alias("z_200"),
    )
    out: dict[str, Any] = {"rows": int(n_rows), "labeled_events": int(n_labeled)}
    if collect:
        out["quality"] = _to_pandas(quality)
        out["label_stats"] = _to_pandas(label_stats)
        out["session_profile"] = _to_pandas(session_profile)
        out["daily_real"] = _to_pandas(daily_real)
        out["sample"] = _to_pandas(labeled.filter(F.col("path_id") == 0).select(
            "ts", "close", "log_ret", "atr", "rv_24", "rsi_14", "z_200", "side", "label", "barrier").limit(5000))
    else:
        for frame in (quality, label_stats, session_profile, daily_real):
            frame.count()
    timings["aggregations_s"] = time.perf_counter() - t
    timings["total_s"] = time.perf_counter() - t0
    out["timings"] = timings
    labeled.unpersist()
    return out


def _to_pandas(frame) -> pd.DataFrame:
    try:
        return frame.toPandas()
    except Exception:  # Fallback sin Arrow
        rows = frame.collect()
        return pd.DataFrame([r.asDict() for r in rows])


def benchmark_spark(csv_path: str, core_counts: tuple[int, ...] = (1, 2, 4, 8), repeats: int = 1,
                    cfg: SparkJobConfig | None = None) -> pd.DataFrame:
    """Escalamiento fuerte de Spark: mismo job con ``local[n]``."""
    rows = []
    for n in core_counts:
        spark = get_spark(f"local[{n}]", app=f"bench-{n}")
        try:
            # Calentamiento (JIT/arranque) excluido de la medición.
            spark.read.csv(csv_path, header=True, schema=SCHEMA).limit(1000).count()
            for rep in range(repeats):
                res = run_job(spark, csv_path, cfg, collect=False)
                rows.append({"workload": "spark_etl_features_labels", "workers": n, "repeat": rep,
                             "tasks": res["rows"], "wall_time_s": res["timings"]["total_s"],
                             "busy_time_s": float("nan"), "load_imbalance": float("nan"),
                             "failures": 0, "retries": 0})
                print(f"[bench] spark local[{n}] rep={rep} T={res['timings']['total_s']:.2f}s")
        finally:
            spark.stop()
    return pd.DataFrame(rows)
