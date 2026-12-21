const BASE = import.meta.env.VITE_API_URL ?? "";

type Coverage = { coverage: number; mean_width: number };

export type Level = "0.5" | "0.8" | "0.9";

export interface Meta {
  airports: string[];
  destinations: Record<string, string[]>;
  airlines_by_route: Record<string, string[]>;
  levels: number[];
  flight_date_range: [string, string];
  source: { label: string; synthetic: boolean };
  trained_at: string;
}

export interface CurvePoint {
  days_until: number;
  book_date: string;
  median: number;
  bands: Record<Level, [number, number]>;
}

export interface Curve {
  points: CurvePoint[];
  cheapest: CurvePoint;
  assumptions: { airline: string; distance: number; duration_min: number; dep_hour: number };
  synthetic: boolean;
}

export interface CurveRequest {
  origin: string;
  destination: string;
  flight_date: string;
  airline: string | null;
  nonstop: boolean;
  basic_economy: boolean;
}

export interface Metrics {
  n_test: number;
  mae: number;
  mape: number;
  median_fare: number;
  intervals: Record<Level, { raw: Coverage; conformal: Coverage; adaptive?: Coverage }>; // adaptive: models trained before ACI lack it
  feature_importance: { feature: string; share: number }[];
}

// On AWS, CloudFront signs each call it forwards to the API's Lambda, and for
// requests with a body Lambda needs the body's SHA-256 in this header.
// It's harmless everywhere else, so it's always sent when the browser can hash.
async function bodyHashHeader(body: RequestInit["body"]): Promise<Record<string, string>> {
  if (typeof body !== "string" || !globalThis.crypto?.subtle) return {};
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(body));
  const hex = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
  return { "x-amz-content-sha256": hex };
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(await bodyHashHeader(init?.body)),
      ...init?.headers,
    },
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `${res.status} ${res.statusText}`);
  }
  return res.json();
}

export const api = {
  meta: () => request<Meta>("/api/flights/meta"),
  metrics: () => request<Metrics>("/api/flights/metrics"),
  curve: (body: CurveRequest) => request<Curve>("/api/flights/curve", { method: "POST", body: JSON.stringify(body) }),
};
