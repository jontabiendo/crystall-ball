PY := .venv/bin/python
ROWS ?= 300000
MAX_ROWS ?= 2000000
.PHONY: demo setup download ingest-kaggle synth ingest train api web test check up down docker-train

setup:            ## create venv + install Python and web deps
	python3 -m venv .venv
	.venv/bin/pip install -e ".[api,dev,data]"
	cd web && npm install

RAW := data/flights/raw

download:         ## download the Kaggle "Flight Prices" dataset (~5 GB zip -> ~31 GB CSV); needs Kaggle auth
	.venv/bin/kaggle datasets download -d dilwong/flightprices -p $(RAW) --unzip

ingest-kaggle:    ## ingest the downloaded Kaggle CSV
	$(PY) -m pipeline ingest $(RAW)/itineraries.csv

synth:            ## generate simulated data (Kaggle schema) and ingest it
	$(PY) -m pipeline synth --rows $(ROWS)

ingest:           ## ingest the real Kaggle file: make ingest CSV=path/to/itineraries.csv
	$(PY) -m pipeline ingest $(CSV)

train:            ## train quantile models + conformal calibration
	$(PY) -m pipeline train --max-rows $(MAX_ROWS)

api:              ## run the API on :8000
	.venv/bin/uvicorn api.main:app --reload --port 8000

web:              ## run the front end on :5173 (proxies /api to :8000)
	cd web && npm run dev

test:
	.venv/bin/pytest -q

check: test       ## tests + front-end typecheck
	cd web && npm run typecheck

up:               ## build + run the full stack in Docker → http://localhost:8080
	docker compose up -d --build

down:
	docker compose down

docker-train:     ## generate data + train inside Docker (no local Python needed)
	docker compose run --rm pipeline synth --rows $(ROWS)
	docker compose run --rm pipeline train --max-rows $(MAX_ROWS)

demo: docker-train up  ## one command: simulated data + training in Docker, then the app → http://localhost:8080
