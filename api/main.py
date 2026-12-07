"""Crystal Ball API. Serves predictions from models trained offline by the
pipeline; nothing is trained per request, so responses stay fast.

    uvicorn api.main:app --reload
"""

import json
import os
from contextlib import asynccontextmanager
from datetime import date

import polars as pl
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from crystalball import MODELS_DIR
from crystalball.domains.flights import features as F
from crystalball.modeling.quantile import LEVELS, QuantileBundle

FLIGHTS_DIR = MODELS_DIR / "flights"
state: dict = {}


def load_models() -> None:
    state.clear()
    if not (FLIGHTS_DIR / "bundle.joblib").exists():
        return
    state["bundle"] = QuantileBundle.load(FLIGHTS_DIR / "bundle.joblib")
    state["routes"] = pl.read_parquet(FLIGHTS_DIR / "route_stats.parquet")
    state["metrics"] = json.loads((FLIGHTS_DIR / "metrics.json").read_text())


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_models()
    yield


app = FastAPI(title="Crystal Ball API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CB_CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_models():
    if "bundle" not in state:
        raise HTTPException(503, "No trained model found. Run `make synth train` (or ingest real data) first.")
    return state["bundle"], state["routes"]


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": "bundle" in state}


@app.get("/api/flights/meta")
def flights_meta():
    bundle, routes = _require_models()
    by_route: dict[str, dict[str, int]] = {}
    for r in routes.iter_rows(named=True):
        key = f"{r['origin']}-{r['destination']}"
        by_route.setdefault(key, {})
        by_route[key][r["airline"]] = by_route[key].get(r["airline"], 0) + r["n"]
    dests: dict[str, list[str]] = {}
    for key in sorted(by_route):
        o, d = key.split("-")
        dests.setdefault(o, []).append(d)
    return {
        "airports": sorted(set(routes["origin"]) | set(routes["destination"])),
        "destinations": dests,
        "airlines_by_route": {k: sorted(v, key=lambda a: -v[a]) for k, v in by_route.items()},
        "levels": sorted(LEVELS),
        "flight_date_range": bundle.meta.get("flight_date_range"),
        "source": bundle.meta.get("source"),
        "trained_at": bundle.meta.get("trained_at"),
    }


@app.get("/api/flights/metrics")
def flights_metrics():
    _require_models()
    return state["metrics"]


class CurveRequest(BaseModel):
    origin: str = Field(min_length=3, max_length=3)
    destination: str = Field(min_length=3, max_length=3)
    flight_date: date
    airline: str | None = Field(None, description="omit for the route's most common airline")
    nonstop: bool = True
    basic_economy: bool = False
    dep_hour: int | None = Field(None, ge=0, le=23)
    max_days: int = Field(60, ge=7, le=60)


def _route_defaults(routes: pl.DataFrame, req: CurveRequest) -> dict:
    route = routes.filter((pl.col("origin") == req.origin) & (pl.col("destination") == req.destination))
    if route.is_empty():
        raise HTTPException(404, f"No data for route {req.origin} -> {req.destination}")
    same_stops = route.filter(pl.col("is_nonstop") == int(req.nonstop))
    candidates = [same_stops, route]
    if req.airline:
        candidates.insert(0, same_stops.filter(pl.col("airline") == req.airline))
    best = next(c for c in candidates if not c.is_empty()).sort("n", descending=True).row(0, named=True)
    return {
        "airline": req.airline or best["airline"],
        "distance": best["distance"],
        "duration_min": best["duration_min"],
        "dep_hour": req.dep_hour if req.dep_hour is not None else round(best["dep_hour"]),
    }


@app.post("/api/flights/curve")
def flights_curve(req: CurveRequest):
    """Predicted fare distribution for booking 1..max_days before departure."""
    bundle, routes = _require_models()
    d = _route_defaults(routes, req)
    frame = F.booking_curve_frame(
        origin=req.origin,
        destination=req.destination,
        flight_date=req.flight_date,
        airline=d["airline"],
        is_nonstop=req.nonstop,
        is_basic_economy=req.basic_economy,
        distance=d["distance"],
        duration_min=d["duration_min"],
        dep_hour=d["dep_hour"],
        max_days=req.max_days,
    )
    qpred = bundle.predict_quantiles(F.to_model_frame(frame, bundle.categories))
    med = bundle.median(qpred)
    bands = bundle.intervals(qpred)

    points = [
        {
            "days_until": int(frame["days_until"][i]),
            "book_date": str(frame["search_date"][i]),
            "median": round(float(med[i]), 2),
            "bands": {str(lv): [round(float(lo[i]), 2), round(float(hi[i]), 2)] for lv, (lo, hi) in bands.items()},
        }
        for i in range(frame.height)
    ]
    cheapest = min(points, key=lambda p: p["median"])
    return {
        "points": points,
        "cheapest": cheapest,
        "assumptions": {**d, "nonstop": req.nonstop, "basic_economy": req.basic_economy},
        "synthetic": bool((bundle.meta.get("source") or {}).get("synthetic")),
    }
