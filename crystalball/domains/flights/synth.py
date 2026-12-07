"""Synthetic itineraries in the Kaggle Expedia `itineraries.csv` schema.

Lets the whole pipeline run end-to-end before the real dataset is
downloaded. The data is SIMULATED; anything trained on it is labelled as
such in the API and UI. Effects built in (so the model has something real
to learn): booking lead time (U-shaped), distance, airline, nonstop
premium, basic-economy discount, day-of-week, summer/holiday peaks,
departure hour, and multiplicative noise.
"""

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

# The 16 airports in the Kaggle dataset, with (lat, lon).
AIRPORTS = {
    "ATL": (33.64, -84.43), "BOS": (42.36, -71.01), "CLT": (35.21, -80.94),
    "DEN": (39.86, -104.67), "DFW": (32.90, -97.04), "DTW": (42.21, -83.35),
    "EWR": (40.69, -74.17), "IAD": (38.95, -77.46), "JFK": (40.64, -73.78),
    "LAX": (33.94, -118.41), "LGA": (40.78, -73.87), "MIA": (25.79, -80.29),
    "OAK": (37.72, -122.22), "ORD": (41.97, -87.91), "PHL": (39.87, -75.24),
    "SFO": (37.62, -122.38),
}
AIRLINES = {  # name -> price multiplier
    "Delta": 1.10, "American Airlines": 1.05, "United": 1.07, "JetBlue Airways": 0.95,
    "Alaska Airlines": 0.97, "Spirit Airlines": 0.70, "Frontier Airlines": 0.72,
}
DOW_MULT = np.array([1.00, 0.92, 0.90, 1.02, 1.15, 1.05, 1.12])  # Mon..Sun
START, END = date(2022, 4, 17), date(2022, 11, 19)


def _haversine_miles(a, b) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


def _lead_mult(days: np.ndarray) -> np.ndarray:
    """Expensive last-minute, cheapest ~3-6 weeks out, a touch higher far out."""
    return 1.0 + 0.9 * np.exp(-days / 6.0) + 0.0025 * np.clip(days - 45, 0, None)


def generate(n_rows: int, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    codes = np.array(list(AIRPORTS))
    coords = np.array(list(AIRPORTS.values()))

    o = rng.integers(0, len(codes), n_rows)
    d = (o + rng.integers(1, len(codes), n_rows)) % len(codes)  # never == o
    great_circle = _haversine_miles(coords[o], coords[d])

    airline_names = np.array(list(AIRLINES))
    airline_idx = rng.integers(0, len(airline_names), n_rows)
    airline_mult = np.array(list(AIRLINES.values()))[airline_idx]

    nonstop = rng.random(n_rows) < np.where(great_circle < 1200, 0.55, 0.35)
    basic = rng.random(n_rows) < 0.2
    distance = np.round(great_circle * np.where(nonstop, 1.0, rng.uniform(1.1, 1.35, n_rows)))
    duration = distance / 8.0 + 35 + np.where(nonstop, 0, rng.uniform(50, 260, n_rows))

    span = (END - START).days
    flight_offset = rng.integers(0, span, n_rows)
    flight_dates = np.datetime64(START) + flight_offset
    days_until = rng.integers(1, 61, n_rows)
    search_dates = flight_dates - days_until
    dow = (flight_dates.astype("datetime64[D]").view("int64") + 3) % 7  # 0=Mon
    month = flight_dates.astype("datetime64[M]").astype(int) % 12 + 1
    season = np.where(np.isin(month, [6, 7, 8]), 1.18, 1.0) * np.where(month == 11, 1.12, 1.0)
    dep_hour = rng.integers(5, 23, n_rows)
    hour_mult = np.where((dep_hour >= 7) & (dep_hour <= 9) | (dep_hour >= 16) & (dep_hour <= 19), 1.08, 0.97)

    base = 45 + 0.12 * distance
    fare = (
        base
        * airline_mult
        * np.where(nonstop, 1.18, 1.0)
        * np.where(basic, 0.80, 1.0)
        * DOW_MULT[dow]
        * season
        * hour_mult
        * _lead_mult(days_until)
        * rng.lognormal(0, 0.17, n_rows)
    )

    hours, mins = (duration // 60).astype(int), (duration % 60).astype(int)
    segs = np.where(nonstop, 1, 2)
    return pl.DataFrame(
        {
            "legId": [f"syn{i:09d}" for i in range(n_rows)],
            "searchDate": search_dates.astype(str),
            "flightDate": flight_dates.astype(str),
            "startingAirport": codes[o],
            "destinationAirport": codes[d],
            "travelDuration": [f"PT{h}H{m}M" for h, m in zip(hours, mins)],
            "isBasicEconomy": np.where(basic, "True", "False"),
            "isRefundable": "False",
            "isNonStop": np.where(nonstop, "True", "False"),
            "totalFare": np.round(fare, 2),
            "seatsRemaining": rng.integers(1, 10, n_rows),
            "totalTravelDistance": distance.astype(int),
            "segmentsAirlineName": ["||".join([a] * s) for a, s in zip(airline_names[airline_idx], segs)],
            "segmentsCabinCode": ["||".join(["coach"] * s) for s in segs],
            "segmentsDepartureTimeRaw": [
                f"{fd}T{h:02d}:{rng_m:02d}:00.000-04:00"
                for fd, h, rng_m in zip(flight_dates.astype(str), dep_hour, rng.integers(0, 60, n_rows))
            ],
        }
    )


def write_csv(path: Path, n_rows: int, seed: int = 7) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    generate(n_rows, seed).write_csv(path)
