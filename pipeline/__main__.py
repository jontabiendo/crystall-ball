"""Offline pipeline. Run from the repo root:

    python -m pipeline synth  --rows 300000          # simulated data, Kaggle schema
    python -m pipeline ingest path/to/itineraries.csv # real Kaggle data
    python -m pipeline train  --max-rows 2000000
"""

import argparse
import json
import time
from pathlib import Path

import polars as pl

from crystalball import DATA_DIR, MODELS_DIR
from crystalball.domains.flights import features as F
from crystalball.domains.flights import ingest as I
from crystalball.domains.flights import synth as S
from crystalball.modeling import quantile as Q

CLEAN = DATA_DIR / "flights" / "clean.parquet"
SOURCE = DATA_DIR / "flights" / "source.json"
OUT = MODELS_DIR / "flights"


def _ingest(csv: Path, synthetic: bool, label: str) -> None:
    t = time.time()
    n = I.ingest(csv, CLEAN)
    SOURCE.write_text(json.dumps({"label": label, "synthetic": synthetic, "csv": str(csv)}, indent=2))
    print(f"ingested {n:,} rows -> {CLEAN} ({time.time() - t:.1f}s)")


def cmd_synth(a):
    csv = DATA_DIR / "flights" / "synthetic_itineraries.csv"
    S.write_csv(csv, a.rows, a.seed)
    print(f"wrote {a.rows:,} synthetic rows -> {csv}")
    _ingest(csv, synthetic=True, label=f"Synthetic sample ({a.rows:,} rows, Kaggle schema)")


def cmd_ingest(a):
    _ingest(Path(a.csv), synthetic=False, label=a.label)


def _load_sample(max_rows: int) -> pl.DataFrame:
    lf = pl.scan_parquet(CLEAN)
    total = lf.select(pl.len()).collect().item()
    if total > max_rows:
        # Hash-based sampling stays lazy/streaming, so 80M rows never load at once.
        keep = int(10_000 * max_rows / total)
        lf = lf.filter(pl.struct(pl.all()).hash(seed=42) % 10_000 < keep)
        print(f"sampling ~{max_rows:,} of {total:,} rows")
    return F.add_features(lf).collect()


def cmd_train(a):
    t0 = time.time()
    df = _load_sample(a.max_rows)
    print(f"loaded {df.height:,} rows ({time.time() - t0:.1f}s)")

    # Some carriers (Spirit, in the Kaggle data) never report distance. Airport-to-airport
    # distance doesn't depend on the airline, so borrow the route's median from other rows.
    missing = df["distance"].null_count()
    if missing:
        route_dist = pl.col("distance").median().over("origin", "destination", "is_nonstop")
        df = df.with_columns(pl.col("distance").fill_null(route_dist).fill_null(pl.col("distance").median().over("origin", "destination")))
        print(f"filled {missing - df['distance'].null_count():,} missing distances from route medians")

    # Time-based split on search date: train on the past, calibrate and test on the future.
    cut_cal, cut_test = df.select(
        pl.col("search_date").quantile(0.70, "nearest").alias("a"),
        pl.col("search_date").quantile(0.85, "nearest").alias("b"),
    ).row(0)
    train = df.filter(pl.col("search_date") < cut_cal)
    cal = df.filter((pl.col("search_date") >= cut_cal) & (pl.col("search_date") < cut_test))
    test = df.filter(pl.col("search_date") >= cut_test)
    print(f"split  train={train.height:,}  calibrate={cal.height:,}  test={test.height:,}")
    if min(train.height, cal.height, test.height) == 0:
        raise SystemExit(
            f"Can't split by search date: the data has only {df['search_date'].n_unique()} distinct search "
            "date(s). Training needs searches spread over time (train on earlier, test on later)."
        )

    categories = {c: sorted(df[c].unique().drop_nulls().to_list()) for c in F.CATEGORICAL}
    X = lambda d: F.to_model_frame(d, categories)  # noqa: E731
    y = lambda d: d[F.TARGET].to_numpy()  # noqa: E731

    params = {"n_estimators": a.trees} if a.trees else None
    t = time.time()
    bundle = Q.fit(X(train), y(train), categories, params)
    print(f"trained {len(Q.QUANTILES)} quantile models ({time.time() - t:.1f}s)")
    # Baseline: split conformal, one fixed widening learned on the calibration window.
    Q.calibrate(bundle, X(cal), y(cal))
    static = dict(bundle.offsets)
    # Adaptive: walk the test window day by day; each day is calibrated on the previous
    # `window` days of fares (all already observed) and ACI corrects the level as it goes.
    # The served offsets are where that walk ends, i.e. tuned to the most recent data.
    later = pl.concat([cal, test])
    day = later["search_date"].cast(pl.Date).cast(pl.Int32).to_numpy()
    start = int(test["search_date"].cast(pl.Date).cast(pl.Int32).min())
    per_row = Q.adaptive_calibrate(bundle, X(later), y(later), day, start=start, window=a.window, gamma=a.gamma)
    in_test = day >= start
    metrics = Q.evaluate(
        bundle, X(test), y(test),
        {"conformal": static, "adaptive": {lv: off[in_test] for lv, off in per_row.items()}},
    )

    source = json.loads(SOURCE.read_text()) if SOURCE.exists() else {"label": "unknown", "synthetic": False}
    bundle.meta.update(
        source=source,
        n_train=train.height,
        n_calibrate=cal.height,
        flight_date_range=[str(df["flight_date"].min()), str(df["flight_date"].max())],
        split_dates={"calibrate_from": str(cut_cal), "test_from": str(cut_test)},
    )
    metrics["source"] = source
    metrics["trained_at"] = bundle.meta["trained_at"]

    OUT.mkdir(parents=True, exist_ok=True)
    bundle.save(OUT / "bundle.joblib")
    F.route_stats(train.lazy()).write_parquet(OUT / "route_stats.parquet")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\ntest MAE ${metrics['mae']:.2f}  (MAPE {metrics['mape']:.1%}, median fare ${metrics['median_fare']:.0f})")
    for level, d in metrics["intervals"].items():
        print(
            f"  {float(level):.0%} range: coverage raw {d['raw']['coverage']:.1%} -> "
            f"static {d['conformal']['coverage']:.1%} -> adaptive {d['adaptive']['coverage']:.1%}"
            f"  (avg width ${d['adaptive']['mean_width']:.0f})"
        )
    print(f"saved -> {OUT}  ({time.time() - t0:.1f}s total)")


def main():
    p = argparse.ArgumentParser(prog="pipeline")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("synth", help="generate simulated data in the Kaggle schema and ingest it")
    s.add_argument("--rows", type=int, default=300_000)
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=cmd_synth)

    s = sub.add_parser("ingest", help="ingest a Kaggle itineraries.csv")
    s.add_argument("csv")
    s.add_argument("--label", default="Kaggle Flight Prices (Expedia, 2022)")
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("train", help="train quantile models + conformal calibration")
    s.add_argument("--max-rows", type=int, default=2_000_000)
    s.add_argument("--trees", type=int, default=None, help="override n_estimators (e.g. 50 for a quick run)")
    s.add_argument("--window", type=int, default=7, help="adaptive calibration: trailing days of fares to calibrate on")
    s.add_argument("--gamma", type=float, default=0.05, help="adaptive calibration: ACI step size (0 = rolling window only)")
    s.set_defaults(fn=cmd_train)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
