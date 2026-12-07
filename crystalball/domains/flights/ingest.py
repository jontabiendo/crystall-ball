"""Raw itineraries CSV -> clean Parquet.

Targets the schema of the Kaggle "Flight Prices" dataset (Expedia, 2022,
`itineraries.csv`, ~80M rows / ~30 GB). Everything is lazy and streamed,
so the full file never has to fit in memory.
"""

from pathlib import Path

import polars as pl

RAW_COLUMNS = [
    "searchDate",
    "flightDate",
    "startingAirport",
    "destinationAirport",
    "travelDuration",
    "isBasicEconomy",
    "isRefundable",
    "isNonStop",
    "totalFare",
    "seatsRemaining",
    "totalTravelDistance",
    "segmentsAirlineName",
    "segmentsDepartureTimeRaw",
    "segmentsCabinCode",
]

MAX_DAYS_UNTIL = 60


def _bool(col: str) -> pl.Expr:
    return pl.col(col).str.to_lowercase() == "true"


def _iso_duration_minutes(col: str) -> pl.Expr:
    """'PT2H29M' / 'P1DT3H' / 'PT45M' -> minutes."""
    c = pl.col(col)
    part = lambda unit: c.str.extract(rf"(\d+){unit}", 1).cast(pl.Int32).fill_null(0)  # noqa: E731
    # The "M" must be the time-part minute, which always follows 'T'.
    minutes = c.str.extract(r"T(?:\d+H)?(\d+)M", 1).cast(pl.Int32).fill_null(0)
    return part("D") * 1440 + part("H") * 60 + minutes


def _all_coach() -> pl.Expr:
    """Every segment is economy. The model has no cabin feature yet, so first,
    business and premium fares would only show up as noise and widen the ranges."""
    return pl.col("segmentsCabinCode").str.split("||").list.eval(pl.element() == "coach").list.all()


def clean(lf: pl.LazyFrame) -> pl.LazyFrame:
    search = pl.col("searchDate").str.to_date("%Y-%m-%d")
    flight = pl.col("flightDate").str.to_date("%Y-%m-%d")
    return (
        lf.select(RAW_COLUMNS)
        .filter(_all_coach())
        .select(
            search.alias("search_date"),
            flight.alias("flight_date"),
            pl.col("startingAirport").alias("origin"),
            pl.col("destinationAirport").alias("destination"),
            pl.col("segmentsAirlineName").str.split("||").list.first().alias("airline"),
            _bool("isNonStop").alias("is_nonstop"),
            _bool("isBasicEconomy").alias("is_basic_economy"),
            _bool("isRefundable").alias("is_refundable"),
            pl.col("totalTravelDistance").cast(pl.Float32, strict=False).alias("distance"),
            _iso_duration_minutes("travelDuration").cast(pl.Float32).alias("duration_min"),
            pl.col("segmentsDepartureTimeRaw").str.slice(11, 2).cast(pl.Int8, strict=False).alias("dep_hour"),
            pl.col("seatsRemaining").cast(pl.Int16, strict=False).alias("seats_remaining"),
            pl.col("totalFare").cast(pl.Float32, strict=False).alias("fare"),
        )
        .with_columns((pl.col("flight_date") - pl.col("search_date")).dt.total_days().cast(pl.Int16).alias("days_until"))
        .filter(
            pl.col("fare").is_between(10, 10_000)
            & pl.col("days_until").is_between(0, MAX_DAYS_UNTIL)
            & pl.col("airline").is_not_null()
            & pl.col("origin").is_not_null()
            & pl.col("destination").is_not_null()
        )
    )


def ingest(src: Path, dest: Path) -> int:
    """Stream `src` CSV into a clean Parquet file at `dest`. Returns row count."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    lf = pl.scan_csv(src, infer_schema=False)  # read all as strings, cast explicitly
    clean(lf).sink_parquet(dest, compression="zstd")
    return pl.scan_parquet(dest).select(pl.len()).collect().item()
