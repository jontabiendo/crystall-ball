"""Feature engineering shared by training (from Parquet) and the API
(from a single user request), so both paths produce identical columns."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import polars as pl

CATEGORICAL = ["origin", "destination", "airline"]
NUMERIC = [
    "days_until",
    "flight_dow",
    "flight_month",
    "flight_dom",
    "is_nonstop",
    "is_basic_economy",
    "distance",
    "duration_min",
    "dep_hour",
]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "fare"


def add_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    fd = pl.col("flight_date")
    return lf.with_columns(
        fd.dt.weekday().cast(pl.Int8).alias("flight_dow"),  # 1=Mon .. 7=Sun
        fd.dt.month().cast(pl.Int8).alias("flight_month"),
        fd.dt.day().cast(pl.Int8).alias("flight_dom"),
        pl.col("is_nonstop").cast(pl.Int8),
        pl.col("is_basic_economy").cast(pl.Int8),
    )


def to_model_frame(df: pl.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Polars -> pandas with categoricals pinned to the training levels."""
    pdf = df.select(FEATURES).to_pandas()
    for c in CATEGORICAL:
        pdf[c] = pd.Categorical(pdf[c], categories=categories[c])
    for c in NUMERIC:
        pdf[c] = pdf[c].astype("float32")
    return pdf


def route_stats(lf: pl.LazyFrame) -> pl.DataFrame:
    """Per (origin, destination, is_nonstop, airline) typical values, used to
    fill in features a user doesn't specify (distance, duration, dep time)."""
    return (
        lf.group_by("origin", "destination", "is_nonstop", "airline")
        .agg(
            pl.len().alias("n"),
            pl.col("distance").median().alias("distance"),
            pl.col("duration_min").median().alias("duration_min"),
            pl.col("dep_hour").median().alias("dep_hour"),
            pl.col("fare").median().alias("median_fare"),
        )
        .sort("origin", "destination", "n", descending=[False, False, True])
        .collect()
    )


def booking_curve_frame(
    *,
    origin: str,
    destination: str,
    flight_date: date,
    airline: str,
    is_nonstop: bool,
    is_basic_economy: bool,
    distance: float,
    duration_min: float,
    dep_hour: float,
    max_days: int,
) -> pl.DataFrame:
    """One row per possible booking day (1..max_days before departure)."""
    days = np.arange(max_days, 0, -1)
    n = len(days)
    return pl.DataFrame(
        {
            "days_until": days,
            "search_date": [flight_date - timedelta(days=int(d)) for d in days],
            "origin": [origin] * n,
            "destination": [destination] * n,
            "airline": [airline] * n,
            "flight_dow": [flight_date.isoweekday()] * n,
            "flight_month": [flight_date.month] * n,
            "flight_dom": [flight_date.day] * n,
            "is_nonstop": [int(is_nonstop)] * n,
            "is_basic_economy": [int(is_basic_economy)] * n,
            "distance": [distance] * n,
            "duration_min": [duration_min] * n,
            "dep_hour": [dep_hour] * n,
        }
    )
