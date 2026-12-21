# Crystal Ball

[![CI](https://github.com/jontabiendo/crystall-ball/actions/workflows/ci.yml/badge.svg)](https://github.com/jontabiendo/crystall-ball/actions/workflows/ci.yml)

Price forecasting with **calibrated uncertainty**. The first domain is flight fares: pick a route and a
departure date, and Crystal Ball shows the most likely fare for every booking day from 60 days out to
the day before. Each fare comes with a range (50/80/90%) that is calibrated to hold up on future data.

**Live:** not deployed yet. Run the whole stack locally with the one command below.
**Portfolio write-up:** [jontabiendo.github.io/work/crystal-ball](https://jontabiendo.github.io/work/crystal-ball/)

## Quick start (one command)

Needs Docker.

```bash
make demo           # simulated data + training in Docker, then the app → http://localhost:8080
```

`make demo` runs `make docker-train` and then `make up`. Stop it with `make down`.
To work on the code without Docker, see [Working on the code](#working-on-the-code) below.

## Architecture

```mermaid
flowchart LR
    CSV["Raw CSV<br/>Kaggle, ~31 GB"] -->|"ingest<br/>Polars, streamed"| PQ["Clean Parquet"]
    SYN["Synthetic generator<br/>same schema"] --> PQ
    PQ -->|"train<br/>hash-sampled rows"| M["models/flights/<br/>LightGBM quantiles<br/>+ conformal calibration"]
    M -->|"loaded once at startup"| API["FastAPI<br/>/api/flights/*"]
    API -->|"JSON"| WEB["React + Plotly<br/>served by nginx"]
    USER(["Browser"]) --> WEB
```

The pipeline runs offline; the API never trains per request, so predictions come back in
milliseconds. In Docker, nginx serves the React build and forwards `/api` to the API, so the browser
only ever talks to one address.

## Trade-offs

| I chose | Instead of | Why | What it costs |
|---|---|---|---|
| One LightGBM model per quantile | A single point-estimate model, or a Bayesian model | Gives a fare *and* a range, trains fast on millions of rows | Seven models to train; quantiles can cross, so each row's predictions are sorted |
| Conformal calibration with daily adaptive recalibration (ACI) | Trusting the raw quantiles, or one fixed calibration | An "80% range" really holds about 80% of fares, even as prices drift with the season | Ranges are 6–8% wider than with fixed calibration |
| Polars, lazy and streamed | pandas | The 31 GB file is cleaned in 23 s with 2.7 GB peak memory, on a laptop | A less familiar API, and some libraries still expect pandas |
| Splitting train/test by search date | A random split | Mirrors real use: train on the past, judge on later searches | The error looks worse than a random split would report, which is the point |
| Training on a 2M-row hash sample | Training on all 82M rows | Training takes minutes instead of hours, and the sample is repeatable | Rare routes get fewer examples |
| Models loaded once when the API starts | Loading per request, or a separate model server | Fast responses with one simple service | New models need an API restart |
| A synthetic data generator in the Kaggle schema | Requiring the Kaggle download | Anyone can run the full pipeline in about 30 seconds | Its numbers aren't real fares; the results table below uses the real data |

## How it works

- **Quantile regression.** One LightGBM model each for the 5th, 10th, 25th, 50th, 75th, 90th and
  95th percentiles. Predicted quantiles are sorted per row so they can never cross.
- **Conformal calibration (CQR).** A held-out calibration window measures how often real fares fall
  outside each raw range, and each range is widened just enough that an "80% range" contains about
  80% of fares.
- **Adaptive recalibration (ACI).** Fares drift with the season, so one fixed widening goes stale.
  Training walks the test period one search day at a time, recalibrating each day on the previous
  7 days of fares. Adaptive Conformal Inference (Gibbs & Candès, 2021) nudges the target level up
  after a day with too many misses and down after too few. The app serves the widening from where
  that walk ends.
- **Honest evaluation.** The data is split by *search date*: train on the past, then calibrate and
  test on later searches. The UI reports the test error and the coverage actually achieved.
- **Built for large data.** Ingestion is lazy and streamed with Polars (`sink_parquet`), and training
  hash-samples rows without loading the full file. The ~30 GB Kaggle file never has to fit in RAM.

## Working on the code

```bash
make setup          # venv + pip + npm install
make synth train    # simulated data in the Kaggle schema, then train (~30s)
make api            # terminal 1 → http://localhost:8000/docs
make web            # terminal 2 → http://localhost:5173
make check          # pytest + TypeScript typecheck
```

### With Docker only

```bash
make demo          # both steps below in one go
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
| Range coverage (test, adaptive) | 50% → **49.8%**, 80% → **80.0%**, 90% → **90.0%** |
| Range coverage (test, fixed calibration) | 50% → 46.2%, 80% → 77.1%, 90% → 87.4% |
| Avg. range width (adaptive vs fixed) | 50%: $103 vs $95 · 80%: $200 vs $189 · 90%: $260 vs $243 |

The test period (searches from September 10 into October, for flights into the November holidays)
drifts away from the calibration window, and coverage under one fixed widening slips week by week
(80% range: 78.0% in the first test week, 75.4% by October). Split conformal guarantees coverage
only when future data looks like the calibration data. Recalibrating daily with ACI holds every
level on target, at the cost of ranges 6–8% wider. Options tried on the same model
(`--window`, `--gamma` on `pipeline train`):

| Calibration | 50% | 80% | 90% |
|---|---|---|---|
| Fixed (split conformal) | 46.2% | 77.1% | 87.4% |
| Fixed, time-weighted (3-day half-life) | 47.1% | 77.6% | 88.1% |
| Rolling 7-day window (`--gamma 0`) | 49.2% | 79.3% | 89.5% |
| Rolling 7-day window + ACI, γ=0.05 (default) | **49.8%** | **80.0%** | **90.0%** |

Not every route follows the textbook booking curve. Boston → SFO nonstop flights in August 2022
got *cheaper* close to departure in the raw data (median $529 when booked 46–60 days out vs. $330
in the last week), and the model reproduces that.

## Deploying to AWS

The live app runs on AWS Lambda (API), S3 (front end) and CloudFront, written as AWS CDK
code in `infra/`. Every push to `main` that passes CI deploys through GitHub Actions, with
short-lived OIDC credentials instead of stored AWS keys. See [infra/README.md](infra/README.md)
for the one-time setup, costs and monitoring.

## Layout

```
crystalball/            shared library
  domains/flights/      ingest (CSV→Parquet), features, synthetic generator
  modeling/quantile.py  quantile LightGBM, conformal + adaptive calibration, evaluation
pipeline/               offline CLI: python -m pipeline {synth,ingest,train}
api/main.py             FastAPI: /api/flights/{meta,curve,metrics}
web/                    React + TypeScript + Vite + Plotly
tests/                  calibration unit tests; end-to-end: synth → ingest → train → API
infra/                  AWS CDK app: Lambda, S3, CloudFront, alarms, GitHub deploy role
data/, models/          generated, git-ignored
```

To add another price domain (hotels, cars, …), add `crystalball/domains/<name>/` with its own ingest
and features. The modeling layer is domain-agnostic.

## Roadmap

- [ ] "Buy now or wait": a classifier for P(fare drops > $X within N days)
- [x] Adaptive conformal calibration to hold coverage under drift
- [ ] Cabin class as a feature (currently coach only)
- [ ] Fan chart showing all confidence levels at once
- [ ] MLflow experiment tracking; compare model variants
- [ ] Small CSV uploads in the UI (size-capped) for user-supplied fares
- [ ] Deploy to AWS: Lambda + S3 + CloudFront, deployed from GitHub Actions (code in `infra/`, going live)
