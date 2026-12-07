"""Quantile LightGBM + split-conformal calibration (CQR).

One LightGBM model per quantile. Intervals are then *conformalized*
(Romano et al., 2019): on a held-out calibration set we measure how far
actual prices fall outside each raw interval and widen it by the
appropriate quantile of those errors, so that an "80% range" really
contains ~80% of future prices.

Split conformal assumes the future looks like the calibration window. Fares
drift with the season, so `adaptive_offsets` also runs Adaptive Conformal
Inference (Gibbs & Candes, 2021) day by day: each day's widening comes from a
trailing window of recent days, and the quantile level is nudged up after a day
with too many misses and down after a day with too few.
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

    def intervals(
        self, qpred: np.ndarray, conformal: bool = True, offsets: dict[float, float | np.ndarray] | None = None
    ) -> dict[float, tuple[np.ndarray, np.ndarray]]:
        """Ranges per coverage level. `offsets` overrides the stored widening (scalar or per row)."""
        offsets = offsets if offsets is not None else (self.offsets if conformal else {})
        out = {}
        for level, (lo_q, hi_q) in LEVELS.items():
            lo, hi = qpred[:, QUANTILES.index(lo_q)], qpred[:, QUANTILES.index(hi_q)]
            off = offsets.get(level, 0.0)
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


def conformity_scores(bundle: QuantileBundle, qpred: np.ndarray, y: np.ndarray) -> dict[float, np.ndarray]:
    """How far each fare falls outside its raw range (negative = inside). A range widened
    by `off` on both sides contains the fare exactly when score <= off."""
    return {lv: np.maximum(lo - y, y - hi) for lv, (lo, hi) in bundle.intervals(qpred, conformal=False).items()}


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """The widening that covers `level` of future scores, with the (n+1)/n finite-sample correction."""
    n = len(scores)
    if n == 0:
        raise ValueError("no calibration scores")
    k = float(np.clip(np.ceil((n + 1) * level) / n, 0.0, 1.0))
    return float(np.quantile(scores, k, method="higher"))


def calibrate(bundle: QuantileBundle, X_cal: pd.DataFrame, y_cal: np.ndarray) -> None:
    """Split conformalized quantile regression: one fixed widening per level."""
    for level, scores in conformity_scores(bundle, bundle.predict_quantiles(X_cal), y_cal).items():
        bundle.offsets[level] = conformal_quantile(scores, level)


@dataclass
class AdaptiveResult:
    row_offsets: np.ndarray  # widening applied to each row on an evaluated day (NaN elsewhere)
    final_offset: float  # widening for the day after the last one seen: what gets served
    final_level: float  # the quantile level ACI has drifted to
    level_path: list[float]  # level used on each evaluated day, in order


def adaptive_offsets(
    scores: np.ndarray, day: np.ndarray, level: float, *, start: int, window: int = 7, gamma: float = 0.05
) -> AdaptiveResult:
    """Adaptive Conformal Inference over daily batches.

    Rows are fares searched on integer `day`. For each day d >= start, the widening is the
    conformal quantile, at the current level, of the scores from days [d - window, d): only
    fares already seen by then. After day d its misses are counted and the level moves
    by gamma * (miss rate - (1 - level)), so a day of too many misses widens tomorrow's ranges.
    """
    row_offsets = np.full(len(scores), np.nan)
    a = level
    path = []
    for d in np.unique(day[day >= start]):
        past = scores[(day >= d - window) & (day < d)]
        today = day == d
        if len(past) == 0:  # gap longer than the window: nothing recent to learn from
            continue
        off = conformal_quantile(past, a)
        row_offsets[today] = off
        path.append(a)
        miss = float(np.mean(scores[today] > off))
        a = float(np.clip(a + gamma * (miss - (1 - level)), 0.0, 1.0))
    last = day.max()
    final = conformal_quantile(scores[(day > last - window) & (day <= last)], a)
    return AdaptiveResult(row_offsets, final, a, path)


def adaptive_calibrate(
    bundle: QuantileBundle,
    X: pd.DataFrame,
    y: np.ndarray,
    day: np.ndarray,
    *,
    start: int,
    window: int = 7,
    gamma: float = 0.05,
) -> dict[float, np.ndarray]:
    """Run ACI per level over rows from day `start` on, warm-started by the days before it.
    Sets the bundle's served offsets to the final state; returns per-row offsets for evaluation."""
    scores = conformity_scores(bundle, bundle.predict_quantiles(X), y)
    per_row, state = {}, {}
    for level, s in scores.items():
        r = adaptive_offsets(s, day, level, start=start, window=window, gamma=gamma)
        per_row[level] = r.row_offsets
        bundle.offsets[level] = r.final_offset
        state[str(level)] = {"final_level": r.final_level, "final_offset": r.final_offset}
    bundle.meta["calibration"] = {"method": "aci", "window_days": window, "gamma": gamma, "levels": state}
    return per_row


def evaluate(
    bundle: QuantileBundle, X: pd.DataFrame, y: np.ndarray, variants: dict[str, dict] | None = None
) -> dict:
    """Error and range coverage on test rows. Coverage is reported for the raw ranges and for
    each named set of offsets in `variants` (default: {"conformal": the bundle's offsets})."""
    qpred = bundle.predict_quantiles(X)
    med = bundle.median(qpred)
    metrics = {
        "n_test": int(len(y)),
        "mae": float(np.mean(np.abs(y - med))),
        "mape": float(np.mean(np.abs(y - med) / y)),
        "median_fare": float(np.median(y)),
        "intervals": {},
    }
    variants = {"raw": {}, **(variants if variants is not None else {"conformal": bundle.offsets})}
    for key, offsets in variants.items():
        for level, (lo, hi) in bundle.intervals(qpred, offsets=offsets).items():
            entry = metrics["intervals"].setdefault(str(level), {})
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
