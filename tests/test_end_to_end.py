"""Synthetic data -> ingest -> train -> API, on a tiny sample."""

import json

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from crystalball.domains.flights import features as F
from crystalball.domains.flights import ingest as I
from crystalball.domains.flights import synth as S
from crystalball.modeling import quantile as Q


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    S.write_csv(d / "raw.csv", 20_000)
    I.ingest(d / "raw.csv", d / "clean.parquet")
    return pl.read_parquet(d / "clean.parquet")


def test_ingest_schema(clean):
    assert clean.height > 19_000
    assert clean["days_until"].is_between(0, 60).all()
    assert clean["duration_min"].min() > 30
    assert set(clean["is_nonstop"].unique()) == {True, False}


def test_iso_duration_parsing():
    df = pl.DataFrame({"d": ["PT2H29M", "PT45M", "P1DT3H", "PT5H"]})
    assert df.select(I._iso_duration_minutes("d")).to_series().to_list() == [149, 45, 1620, 300]


def test_only_all_coach_itineraries_kept(tmp_path):
    raw = S.generate(4).with_columns(
        pl.Series("segmentsCabinCode", ["coach", "coach||coach", "coach||first", "business"])
    )
    raw.write_csv(tmp_path / "raw.csv")
    assert I.ingest(tmp_path / "raw.csv", tmp_path / "clean.parquet") == 2


@pytest.fixture(scope="module")
def trained(clean, tmp_path_factory):
    df = F.add_features(clean.lazy()).collect()
    cats = {c: sorted(df[c].unique().to_list()) for c in F.CATEGORICAL}
    tr, cal, te = df[:12_000], df[12_000:16_000], df[16_000:]
    b = Q.fit(F.to_model_frame(tr, cats), tr["fare"].to_numpy(), cats, {"n_estimators": 40})
    Q.calibrate(b, F.to_model_frame(cal, cats), cal["fare"].to_numpy())
    out = tmp_path_factory.mktemp("models") / "flights"
    b.meta.update(source={"label": "test", "synthetic": True}, flight_date_range=["2022-04-17", "2022-11-18"])
    b.save(out / "bundle.joblib")
    F.route_stats(tr.lazy()).write_parquet(out / "route_stats.parquet")
    (out / "metrics.json").write_text(json.dumps(Q.evaluate(b, F.to_model_frame(te, cats), te["fare"].to_numpy())))
    return b, out


def test_quantiles_sorted_and_intervals_nested(trained, clean):
    b, _ = trained
    df = F.add_features(clean.head(200).lazy()).collect()
    q = b.predict_quantiles(F.to_model_frame(df, b.categories))
    assert (np.diff(q, axis=1) >= 0).all()
    iv = b.intervals(q)
    widths = {lv: (hi - lo).mean() for lv, (lo, hi) in iv.items()}
    assert widths[0.5] < widths[0.8] < widths[0.9]


def test_adaptive_calibration_reports_and_serves(trained, clean):
    b, _ = trained
    df = F.add_features(clean.lazy()).collect()[12_000:]
    X, y = F.to_model_frame(df, b.categories), df["fare"].to_numpy()
    day = np.arange(len(df)) // 500  # 16 pseudo-days of 500 fares; test from day 8
    static = dict(b.offsets)
    per_row = Q.adaptive_calibrate(b, X, y, day, start=8, window=3)
    try:
        test = day >= 8
        m = Q.evaluate(b, X[test], y[test], {"conformal": static, "adaptive": {lv: o[test] for lv, o in per_row.items()}})
        for lv in ("0.5", "0.8", "0.9"):
            assert set(m["intervals"][lv]) == {"raw", "conformal", "adaptive"}
            assert abs(m["intervals"][lv]["adaptive"]["coverage"] - float(lv)) < 0.05
        assert b.meta["calibration"]["method"] == "aci"
        assert b.offsets != static  # served offsets now come from the end of the walk
    finally:
        b.offsets = static  # the bundle fixture is shared with the API test


def test_api_curve(trained, monkeypatch):
    _, out = trained
    import api.main as m

    monkeypatch.setattr(m, "FLIGHTS_DIR", out)
    with TestClient(m.app) as client:
        meta = client.get("/api/flights/meta").json()
        origin = meta["airports"][0]
        dest = meta["destinations"][origin][0]
        r = client.post(
            "/api/flights/curve",
            json={"origin": origin, "destination": dest, "flight_date": "2022-07-15", "max_days": 30},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert len(body["points"]) == 30
        p = body["points"][0]
        assert p["bands"]["0.9"][0] <= p["median"] <= p["bands"]["0.9"][1]
        assert body["synthetic"] is True

        assert client.post("/api/flights/curve", json={"origin": "XXX", "destination": "YYY", "flight_date": "2022-07-15"}).status_code == 404
