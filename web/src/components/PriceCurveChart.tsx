import { useEffect, useRef, useState } from "react";
import Plotly from "plotly.js-dist-min";
import type { CurvePoint, Level } from "../api";

interface Props {
  points: CurvePoint[];
  cheapest: CurvePoint;
  level: Level;
}

const cssVar = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const pct = (level: Level) => `${Math.round(Number(level) * 100)}%`;

/** Re-render when the OS light/dark preference flips, so Plotly picks up the new CSS colors. */
function useColorScheme() {
  const query = window.matchMedia("(prefers-color-scheme: dark)");
  const [dark, setDark] = useState(query.matches);
  useEffect(() => {
    const onChange = (e: MediaQueryListEvent) => setDark(e.matches);
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  }, [query]);
  return dark;
}

export function PriceCurveChart({ points, cheapest, level }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const dark = useColorScheme();

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const c = {
      series: cssVar("--series-1"),
      band: cssVar("--band"),
      surface: cssVar("--surface-1"),
      text: cssVar("--text-primary"),
      muted: cssVar("--text-secondary"),
      grid: cssVar("--grid"),
    };
    const x = points.map((p) => p.days_until);
    const lo = points.map((p) => p.bands[level][0]);
    const hi = points.map((p) => p.bands[level][1]);
    const far = points[0];

    const data: Plotly.Data[] = [
      { x, y: lo, type: "scatter", mode: "lines", line: { width: 0 }, hoverinfo: "skip" },
      {
        x, y: hi, type: "scatter", mode: "lines", line: { width: 0 },
        fill: "tonexty", fillcolor: c.band, hoverinfo: "skip",
      },
      {
        x, y: points.map((p) => p.median), type: "scatter", mode: "lines",
        line: { color: c.series, width: 2, shape: "spline", smoothing: 0.6 },
        customdata: points.map((p) => [p.bands[level][0], p.bands[level][1], p.book_date]),
        hovertemplate:
          "<b>Book %{x} days out</b> · %{customdata[2]}<br>" +
          "Most likely <b>$%{y:,.0f}</b><br>" +
          `${pct(level)} range $%{customdata[0]:,.0f} – $%{customdata[1]:,.0f}<extra></extra>`,
      },
      {
        x: [cheapest.days_until], y: [cheapest.median], type: "scatter", mode: "text+markers",
        marker: { size: 10, color: c.series, line: { color: c.surface, width: 2 } },
        text: [`Cheapest · ${cheapest.days_until} days out`],
        // Keep the label inside the plot when the point sits near either end of the (reversed) x axis.
        textposition: cheapest.days_until <= 12 ? "bottom left" : cheapest.days_until >= 50 ? "bottom right" : "bottom center",
        textfont: { color: c.text, size: 12 }, hoverinfo: "skip",
      },
    ];

    const layout: Partial<Plotly.Layout> = {
      margin: { l: 56, r: 16, t: 8, b: 48 },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: "inherit", color: c.muted, size: 12 },
      showlegend: false,
      hovermode: "x",
      hoverlabel: { bgcolor: c.surface, bordercolor: c.grid, font: { color: c.text } },
      xaxis: {
        title: { text: "Days before departure" },
        // Fixed range (reversed: far-out on the left). Autorange would stretch the axis to fit the
        // "Cheapest" text label, which on a phone pushed the axis out to 100 days.
        range: [far.days_until + 0.5, 0.5],
        gridcolor: c.grid, zeroline: false, fixedrange: true,
        showspikes: true, spikemode: "across", spikethickness: 1, spikecolor: c.muted, spikedash: "dot",
      },
      yaxis: { tickprefix: "$", tickformat: ",.0f", gridcolor: c.grid, zeroline: false, fixedrange: true, rangemode: "tozero" },
      annotations: [
        {
          x: far.days_until, y: far.bands[level][1], text: `${pct(level)} likely range`,
          showarrow: false, xanchor: "left", yanchor: "bottom", font: { color: c.muted, size: 12 },
        },
      ],
    };

    Plotly.react(el, data, layout, { displayModeBar: false, responsive: true });
  }, [points, cheapest, level, dark]);

  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);

  return <div ref={ref} className="chart" role="img" aria-label={`Predicted fare by booking day with ${pct(level)} range`} />;
}
