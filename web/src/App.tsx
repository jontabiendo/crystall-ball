import { useEffect, useMemo, useState } from "react";
import { api, type Curve, type Level, type Meta, type Metrics } from "./api";
import { PriceCurveChart } from "./components/PriceCurveChart";

const LEVELS: Level[] = ["0.5", "0.8", "0.9"];
const usd = (n: number) => `$${Math.round(n).toLocaleString()}`;
const pct = (n: number, digits = 0) => `${(n * 100).toFixed(digits)}%`;

const FEATURE_LABELS: Record<string, string> = {
  days_until: "Days before departure",
  distance: "Distance",
  airline: "Airline",
  is_nonstop: "Nonstop",
  is_basic_economy: "Basic economy",
  flight_dow: "Day of week",
  flight_month: "Month",
  flight_dom: "Day of month",
  duration_min: "Trip duration",
  dep_hour: "Departure hour",
  origin: "Origin",
  destination: "Destination",
};

function midpoint([a, b]: [string, string]) {
  const t = (new Date(a).getTime() + new Date(b).getTime()) / 2;
  return new Date(t).toISOString().slice(0, 10);
}

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const adaptive = metrics !== null && metrics.intervals["0.8"].adaptive !== undefined;
  const [error, setError] = useState<string | null>(null);

  const [origin, setOrigin] = useState("");
  const [destination, setDestination] = useState("");
  const [flightDate, setFlightDate] = useState("");
  const [airline, setAirline] = useState("");
  const [nonstop, setNonstop] = useState(true);
  const [basicEconomy, setBasicEconomy] = useState(false);
  const [level, setLevel] = useState<Level>("0.8");
  const [showTable, setShowTable] = useState(false);

  const [curve, setCurve] = useState<Curve | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    Promise.all([api.meta(), api.metrics()])
      .then(([m, mt]) => {
        setMeta(m);
        setMetrics(mt);
        const o = m.airports.includes("BOS") ? "BOS" : m.airports[0];
        const dests = m.destinations[o] ?? [];
        setOrigin(o);
        setDestination(dests.includes("SFO") ? "SFO" : dests[0]);
        setFlightDate(midpoint(m.flight_date_range));
      })
      .catch((e) => setError(e.message));
  }, []);

  const destinations = meta?.destinations[origin] ?? [];
  const airlines = meta?.airlines_by_route[`${origin}-${destination}`] ?? [];

  useEffect(() => {
    if (!origin || !destination || !flightDate) return;
    setLoading(true);
    api
      .curve({ origin, destination, flight_date: flightDate, airline: airline || null, nonstop, basic_economy: basicEconomy })
      .then((c) => {
        setCurve(c);
        setError(null);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, [origin, destination, flightDate, airline, nonstop, basicEconomy]);

  const lastMinute = useMemo(() => curve?.points.find((p) => p.days_until === 3), [curve]);

  function changeOrigin(o: string) {
    setOrigin(o);
    const dests = meta?.destinations[o] ?? [];
    if (!dests.includes(destination)) setDestination(dests[0]);
    setAirline("");
  }

  return (
    <div className="viz-root">
      <header>
        <h1>
          Crystal Ball <span className="subtitle">Flight price forecasts</span>
        </h1>
        <p className="lede">
          When should you book? Predicted fares with calibrated ranges, from booking 60 days out to the day before.
        </p>
      </header>

      {meta?.source?.synthetic && (
        <div className="notice" role="status">
          <strong>Simulated data.</strong> This model is trained on a synthetic sample in the Kaggle Expedia schema.
          Swap in the real dataset with <code>make ingest CSV=…</code>.
        </div>
      )}
      {error && (
        <div className="notice error" role="alert">
          <strong>Error:</strong> {error}
        </div>
      )}

      {meta && (
        <section className="controls" aria-label="Trip settings">
          <label>
            From
            <select value={origin} onChange={(e) => changeOrigin(e.target.value)}>
              {meta.airports.filter((a) => meta.destinations[a]).map((a) => <option key={a}>{a}</option>)}
            </select>
          </label>
          <label>
            To
            <select value={destination} onChange={(e) => { setDestination(e.target.value); setAirline(""); }}>
              {destinations.map((d) => <option key={d}>{d}</option>)}
            </select>
          </label>
          <label>
            Departure date
            <input
              type="date"
              value={flightDate}
              min={meta.flight_date_range[0]}
              max={meta.flight_date_range[1]}
              onChange={(e) => e.target.value && setFlightDate(e.target.value)}
            />
          </label>
          <label>
            Airline
            <select value={airline} onChange={(e) => setAirline(e.target.value)}>
              <option value="">Most common on route</option>
              {airlines.map((a) => <option key={a}>{a}</option>)}
            </select>
          </label>
          <div className="toggles">
            <label className="check">
              <input type="checkbox" checked={nonstop} onChange={(e) => setNonstop(e.target.checked)} /> Nonstop
            </label>
            <label className="check">
              <input type="checkbox" checked={basicEconomy} onChange={(e) => setBasicEconomy(e.target.checked)} /> Basic economy
            </label>
          </div>
          <label className="level">
            Confidence <output>{pct(Number(level))}</output>
            <input
              type="range"
              min={0}
              max={LEVELS.length - 1}
              step={1}
              value={LEVELS.indexOf(level)}
              onChange={(e) => setLevel(LEVELS[Number(e.target.value)])}
              aria-valuetext={`${pct(Number(level))} range`}
            />
          </label>
        </section>
      )}

      {curve && (
        <>
          <section className="tiles" aria-label="Summary">
            <div className="tile">
              <span className="tile-label">Best time to book</span>
              <span className="tile-value">{curve.cheapest.days_until} days out</span>
              <span className="tile-sub">around {curve.cheapest.book_date}</span>
            </div>
            <div className="tile">
              <span className="tile-label">Most likely fare then</span>
              <span className="tile-value">{usd(curve.cheapest.median)}</span>
              <span className="tile-sub">
                {pct(Number(level))} range {usd(curve.cheapest.bands[level][0])} – {usd(curve.cheapest.bands[level][1])}
              </span>
            </div>
            {lastMinute && (
              <div className="tile">
                <span className="tile-label">If you wait until 3 days out</span>
                <span className="tile-value">{usd(lastMinute.median)}</span>
                <span className="tile-sub">
                  {lastMinute.median - curve.cheapest.median >= 10
                    ? `+${usd(lastMinute.median - curve.cheapest.median)} vs. best`
                    : "about the same as best"}
                </span>
              </div>
            )}
          </section>

          <section className={`card ${loading ? "loading" : ""}`}>
            <div className="card-head">
              <h2>
                Predicted fare by booking day · {origin} → {destination}, {flightDate}
              </h2>
              <button className="link" onClick={() => setShowTable((s) => !s)}>
                {showTable ? "Show chart" : "Show table"}
              </button>
            </div>
            <p className="assumptions">
              {curve.assumptions.airline} · {nonstop ? "nonstop" : "1+ stops"} · ~{Math.round(curve.assumptions.distance)} mi ·
              departs ~{String(curve.assumptions.dep_hour).padStart(2, "0")}:00
            </p>
            {showTable ? (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr><th>Days out</th><th>Book on</th><th>Most likely</th><th>{pct(Number(level))} range</th></tr>
                  </thead>
                  <tbody>
                    {curve.points.map((p) => (
                      <tr key={p.days_until} className={p === curve.cheapest ? "best" : ""}>
                        <td>{p.days_until}</td>
                        <td>{p.book_date}</td>
                        <td>{usd(p.median)}</td>
                        <td>{usd(p.bands[level][0])} – {usd(p.bands[level][1])}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <PriceCurveChart points={curve.points} cheapest={curve.cheapest} level={level} />
            )}
          </section>
        </>
      )}

      {metrics && (
        <section className="card">
          <h2>How accurate is this?</h2>
          <p className="assumptions">
            Tested on {metrics.n_test.toLocaleString()} fares from searches made <em>after</em> the training period.
          </p>
          <div className="accuracy">
            <div>
              <h3>Typical error</h3>
              <p className="big">{usd(metrics.mae)}</p>
              <p className="assumptions">
                Off by {pct(metrics.mape, 1)} on average (median fare {usd(metrics.median_fare)}).
              </p>
              <h3>Do the ranges hold up?</h3>
              <table>
                <thead>
                  <tr>
                    <th>Range</th><th>Actual fares inside</th><th>Avg. width</th>
                    {adaptive && <th>With fixed calibration</th>}
                  </tr>
                </thead>
                <tbody>
                  {LEVELS.map((lv) => {
                    const iv = metrics.intervals[lv];
                    const shown = iv.adaptive ?? iv.conformal;
                    return (
                      <tr key={lv}>
                        <td>{pct(Number(lv))}</td>
                        <td>{pct(shown.coverage, 1)}</td>
                        <td>{usd(shown.mean_width)}</td>
                        {adaptive && <td className="muted">{pct(iv.conformal.coverage, 1)}</td>}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              {adaptive && (
                <p className="assumptions">
                  Ranges are recalibrated daily on the last week of fares, so they keep up as prices shift with the season.
                  A one-off calibration falls short as the test period drifts.
                </p>
              )}
            </div>
            <div>
              <h3>What drives the price</h3>
              <ul className="bars">
                {metrics.feature_importance.slice(0, 8).map((f) => (
                  <li key={f.feature}>
                    <span className="bar-label">{FEATURE_LABELS[f.feature] ?? f.feature}</span>
                    <span className="bar-track">
                      <span className="bar" style={{ width: `${(f.share / metrics.feature_importance[0].share) * 100}%` }} />
                    </span>
                    <span className="bar-value">{pct(f.share)}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </section>
      )}

      <footer>
        {meta && <>Data: {meta.source?.label} · model trained {meta.trained_at?.slice(0, 10)} · </>}
        Quantile LightGBM with adaptive conformal calibration
      </footer>
    </div>
  );
}
