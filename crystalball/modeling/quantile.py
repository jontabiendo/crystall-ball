"""Quantile LightGBM + split-conformal calibration (CQR).

One LightGBM model per quantile. Intervals are then *conformalized*
(Romano et al., 2019): on a held-out calibration set we measure how far
actual prices fall outside each raw interval and widen it by the
appropriate quantile of those errors, so that an "80% range" really
contains ~80% of future prices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
LEVELS = {0.5: (0.25, 0.75), 0.8: (0.10, 0.90), 0.9: (0.05, 0.95)}  # coverage -> (lo, hi)

DEFAULT_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.9,
    verbose=-1,
    n_jobs=-1,
)


@dataclass
class QuantileBundle:
    models: dict[float, lgb.LGBMRegressor]
    categories: dict[str, list[str]]
    features: list[str]
    offsets: dict[float, float] = field(default_factory=dict)  # level -> conformal widening
    meta: dict = field(default_factory=dict)

    def predict_quantiles(self, X: pd.DataFrame) -> np.ndarray:
        """(n_rows, n_quantiles), sorted per row so quantiles never cross."""
        preds = np.column_stack([self.models[q].predict(X[self.features]) for q in QUANTILES])
        return np.sort(preds, axis=1)

    def intervals(self, qpred: np.ndarray, conformal: bool = True) -> dict[float, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for level, (lo_q, hi_q) in LEVELS.items():
            lo, hi = qpred[:, QUANTILES.index(lo_q)], qpred[:, QUANTILES.index(hi_q)]
            off = self.offsets.get(level, 0.0) if conformal else 0.0
            out[level] = (np.maximum(lo - off, 0.0), hi + off)
        return out

    def median(self, qpred: np.ndarray) -> np.ndarray:
        return qpred[:, QUANTILES.index(0.5)]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "QuantileBundle":
        return joblib.load(path)


def fit(X: pd.DataFrame, y: np.ndarray, categories: dict[str, list[str]], params: dict | None = None) -> QuantileBundle:
    params = {**DEFAULT_PARAMS, **(params or {})}
    models = {}
    for q in QUANTILES:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, **params)
        m.fit(X, y)
        models[q] = m
    return QuantileBundle(
        models=models,
        categories=categories,
        features=list(X.columns),
        meta={"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "params": params},
    )


def calibrate(bundle: QuantileBundle, X_cal: pd.DataFrame, y_cal: np.ndarray) -> None:
    """Conformalized quantile regression: set per-level widening offsets."""
    qpred = bundle.predict_quantiles(X_cal)
    raw = bundle.intervals(qpred, conformal=False)
    n = len(y_cal)
    for level, (lo, hi) in raw.items():
        scores = np.maximum(lo - y_cal, y_cal - hi)
        k = min(np.ceil((n + 1) * level) / n, 1.0)
        bundle.offsets[level] = float(np.quantile(scores, k, method="higher"))


def evaluate(bundle: QuantileBundle, X: pd.DataFrame, y: np.ndarray) -> dict:
    qpred = bundle.predict_quantiles(X)
    med = bundle.median(qpred)
    metrics = {
        "n_test": int(len(y)),
        "mae": float(np.mean(np.abs(y - med))),
        "mape": float(np.mean(np.abs(y - med) / y)),
        "median_fare": float(np.median(y)),
        "intervals": {},
    }
    for conformal in (False, True):
        for level, (lo, hi) in bundle.intervals(qpred, conformal=conformal).items():
            entry = metrics["intervals"].setdefault(str(level), {})
            key = "conformal" if conformal else "raw"
            entry[key] = {
                "coverage": float(np.mean((y >= lo) & (y <= hi))),
                "mean_width": float(np.mean(hi - lo)),
            }
    imp = bundle.models[0.5].booster_.feature_importance(importance_type="gain")
    total = imp.sum() or 1.0
    metrics["feature_importance"] = sorted(
        ({"feature": f, "share": float(v / total)} for f, v in zip(bundle.features, imp)),
        key=lambda d: -d["share"],
    )
    return metrics
