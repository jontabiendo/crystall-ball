#!/usr/bin/env bash
# Checks a running Crystal Ball: the API is up with a model loaded, and one fare
# curve comes back. Usage: smoke-test.sh BASE_URL [ATTEMPTS]
# The curve request sends x-amz-content-sha256, as the browser does, because
# CloudFront needs it to forward a POST to the API's Lambda.
# Set CHECK_PAGE=1 to also check that the front end's page loads.
set -euo pipefail
base="${1:?usage: smoke-test.sh BASE_URL [ATTEMPTS]}"
attempts="${2:-20}"

for i in $(seq 1 "$attempts"); do
  if health=$(curl -fsS --max-time 30 "$base/api/health"); then break; fi
  if [ "$i" = "$attempts" ]; then echo "API never answered at $base/api/health"; exit 1; fi
  echo "waiting for the API ($i/$attempts)"
  sleep 10
done
echo "health: $health"
if [ "$(echo "$health" | jq -r .model_loaded)" != "true" ]; then
  echo "API is up but no model is loaded"
  exit 1
fi

meta=$(curl -fsS --max-time 30 "$base/api/flights/meta")
origin=$(echo "$meta" | jq -r '.destinations | keys[0]')
dest=$(echo "$meta" | jq -r --arg o "$origin" '.destinations[$o][0]')
flight_date=$(echo "$meta" | jq -r '.flight_date_range[1]')
body=$(jq -cn --arg o "$origin" --arg d "$dest" --arg f "$flight_date" \
  '{origin: $o, destination: $d, flight_date: $f, airline: null, nonstop: false, basic_economy: false}')
hash=$(printf '%s' "$body" | sha256sum | cut -d' ' -f1)

curve=$(curl -fsS --max-time 30 -X POST "$base/api/flights/curve" \
  -H "Content-Type: application/json" -H "x-amz-content-sha256: $hash" -d "$body")
points=$(echo "$curve" | jq '.points | length')
if [ "$points" -le 0 ]; then
  echo "fare curve came back empty"
  exit 1
fi
echo "fare curve $origin -> $dest on $flight_date: $points booking days, cheapest median \$$(echo "$curve" | jq .cheapest.median)"

if [ "${CHECK_PAGE:-0}" = "1" ]; then
  if ! curl -fsS --max-time 30 "$base/" | grep -q '<div id="root">'; then
    echo "front end page didn't load"
    exit 1
  fi
  echo "front end page loads"
fi
