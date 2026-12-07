# Crystal Ball

Price forecasting with **calibrated uncertainty**. The first domain is flight fares: pick a route and a
departure date, and Crystal Ball shows the most likely fare for every booking day from 60 days out to
the day before. Each fare comes with a range (50/80/90%) that is calibrated to hold up on future data.

## How it works

```
raw CSV ──ingest──▶ clean Parquet ──train──▶ models/flights/ ──▶ FastAPI ──▶ React + Plotly
(Polars, streamed)                (LightGBM quantiles      (loads once,      (range band, confidence
                                   + conformal calibration) predicts in ms)   slider, accuracy panel)
```

- **Quantile regression.** One LightGBM model each for the 5th, 10th, 25th, 50th, 75th, 90th and
  95th percentiles. Predicted quantiles are sorted per row so they can never cross.
- **Conformal calibration (CQR).** A held-out calibration window measures how often real fares fall
  outside each raw range, and each range is widened just enough that an "80% range" contains about
  80% of fares.
- **Honest evaluation.** The data is split by *search date*: train on the past, then calibrate and
  test on later searches. The UI reports the test error and the coverage actually achieved.
- **Built for large data.** Ingestion is lazy and streamed with Polars (`sink_parquet`), and training
  hash-samples rows without loading the full file. The ~30 GB Kaggle file never has to fit in RAM.

## Quick start

```bash
make setup          # venv + pip + npm install
make synth train    # simulated data in the Kaggle schema, then train (~30s)
make api            # terminal 1 → http://localhost:8000/docs
make web            # terminal 2 → http://localhost:5173
make check          # pytest + TypeScript typecheck
```

### With Docker only

```bash
make docker-train   # synthetic data + training inside the pipeline container
make up             # api + nginx-served web → http://localhost:8080
make down
```

`docker compose` runs three services: `api` (FastAPI, with `./models` mounted read-only), `web`
(built React app served by nginx, which forwards `/api` to the API) and `pipeline` (the same Python
image, run on demand, writing to `./data` and `./models` as your user).

## Using the real data

1. Get `itineraries.csv` from the Kaggle **"Flight Prices"** dataset (dilwong; Expedia, 2022): either
   `make download` (needs Kaggle auth: `.venv/bin/kaggle auth login`) or a manual download copied to
   `data/flights/raw/`. On WSL, copy it off `/mnt/c` first; reading from the Windows drive is slow.
2. `make ingest-kaggle` (or `make ingest CSV=/path/to/itineraries.csv`)
3. `make train` (samples 2M rows by default; set `MAX_ROWS=…` to change)

Only all-coach itineraries are kept, since the model has no cabin-class feature yet. Missing
distances (Spirit never reports them) are filled with the route's median distance.

### Results on the Kaggle data

| | |
|---|---|
| Raw file | 31 GB CSV, 82.1M rows → **81.9M** coach itineraries |
| Ingest | **23 s**, 2.7 GB peak memory → 414 MB Parquet |
| Coverage | 235 routes, 14 airlines, searches 2022-04-16 → 2022-10-05 (171 days) |
| Training | 2M-row sample: 1.4M train / 0.3M calibrate / 0.3M test, split by search date |
| Error (test) | **MAE $71**, 23% (median fare $268) |
| Range coverage (test) | 50% → 46%, 80% → 77%, 90% → 87% |

The ranges fall about 3 points short of target at every level. The test period (searches in late
September and October, for flights into the November holidays) differs from the calibration window.
Split conformal guarantees coverage only when future data looks like the calibration data, and
under drift like this it undershoots. Time-weighted or adaptive conformal methods are the fix (see
the roadmap).

Not every route follows the textbook booking curve. Boston → SFO nonstop flights in August 2022
got *cheaper* close to departure in the raw data (median $529 when booked 46–60 days out vs. $330
in the last week), and the model reproduces that.

## Layout

```
crystalball/            shared library
  domains/flights/      ingest (CSV→Parquet), features, synthetic generator
  modeling/quantile.py  quantile LightGBM, conformal calibration, evaluation
pipeline/               offline CLI: python -m pipeline {synth,ingest,train}
api/main.py             FastAPI: /api/flights/{meta,curve,metrics}
web/                    React + TypeScript + Vite + Plotly
tests/                  end-to-end: synth → ingest → train → API
data/, models/          generated, git-ignored
```

To add another price domain (hotels, cars, …), add `crystalball/domains/<name>/` with its own ingest
and features. The modeling layer is domain-agnostic.

## Roadmap

- [ ] "Buy now or wait": a classifier for P(fare drops > $X within N days)
- [ ] Adaptive / time-weighted conformal calibration to hold coverage under drift
- [ ] Cabin class as a feature (currently coach only)
- [ ] Fan chart showing all confidence levels at once
- [ ] MLflow experiment tracking; compare model variants
- [ ] Small CSV uploads in the UI (size-capped) for user-supplied fares
- [ ] Deploy (front end: Vercel/GitHub Pages, API: Fly.io/Render, data: Cloudflare R2)
