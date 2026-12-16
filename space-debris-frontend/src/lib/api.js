const DEFAULT_API_BASE = (
  import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export function getApiBase() {
  try {
    const saved = localStorage.getItem("spacedeb_api_base");
    if (saved && saved.trim()) return saved.trim().replace(/\/+$/, "");
  } catch {
    // ignore storage errors
  }
  return DEFAULT_API_BASE;
}

export function setApiBase(url) {
  try {
    const clean = (url || "").trim().replace(/\/+$/, "");
    if (clean) localStorage.setItem("spacedeb_api_base", clean);
    else localStorage.removeItem("spacedeb_api_base");
  } catch {
    // ignore
  }
}

async function requestJson(path, { method = "GET", body, baseUrl, signal } = {}) {
  const root = (baseUrl || getApiBase()).replace(/\/+$/, "");
  const res = await fetch(`${root}${path}`, {
    method,
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal,
  });

  let data = null;
  const text = await res.text();
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text || `HTTP ${res.status}` };
  }

  if (!res.ok) {
    const detail =
      typeof data?.detail === "string"
        ? data.detail
        : Array.isArray(data?.detail)
          ? data.detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
          : `Request failed (HTTP ${res.status})`;
    const err = new Error(detail);
    err.status = res.status;
    err.payload = data;
    throw err;
  }

  return data;
}

export const api = {
  health: (baseUrl) => requestJson("/health", { baseUrl }),
  getLiveGroups: (baseUrl) => requestJson("/simulate/live-catalog/groups", { baseUrl }),
  runLiveScan: (options = {}, baseUrl) =>
    requestJson("/simulate/live-scan", { method: "POST", body: options, baseUrl }),
  runAvoidance: (payload, baseUrl) =>
    requestJson("/simulate/avoidance", { method: "POST", body: payload, baseUrl }),
  runTradeSpace: (payload, baseUrl) =>
    requestJson("/simulate/trade-space", { method: "POST", body: payload, baseUrl }),
  exportCdm: (payload, baseUrl) =>
    requestJson("/simulate/cdm", { method: "POST", body: payload, baseUrl }),
  runMonteCarlo: (payload, baseUrl) =>
    requestJson("/simulate/monte-carlo", { method: "POST", body: payload, baseUrl }),
  runSimulation: (payload, baseUrl) =>
    requestJson("/simulate/", { method: "POST", body: payload, baseUrl }),
  getManualPreset: (baseUrl) => requestJson("/simulate/presets/manual-leo", { baseUrl }),
  getSpaceOverview: (forceRefresh = false, baseUrl) =>
    requestJson(`/space/overview?force_refresh=${forceRefresh ? "true" : "false"}`, { baseUrl }),
  getSpaceWeather: (forceRefresh = false, baseUrl) =>
    requestJson(`/space/weather?force_refresh=${forceRefresh ? "true" : "false"}`, { baseUrl }),
  getSpaceMissions: (includeIss = true, baseUrl) =>
    requestJson(`/space/missions?include_iss=${includeIss ? "true" : "false"}`, { baseUrl }),
  getIssLive: (forceRefresh = false, baseUrl) =>
    requestJson(`/space/iss?force_refresh=${forceRefresh ? "true" : "false"}`, { baseUrl }),
  getSpaceEvents: (forceRefresh = false, baseUrl) =>
    requestJson(`/space/events?force_refresh=${forceRefresh ? "true" : "false"}`, { baseUrl }),
  getDsnLive: (forceRefresh = false, baseUrl) =>
    requestJson(`/space/dsn?force_refresh=${forceRefresh ? "true" : "false"}`, { baseUrl }),
  getOrrery: (epochUtc = null, baseUrl) =>
    requestJson(
      epochUtc ? `/space/orrery?epoch_utc=${encodeURIComponent(epochUtc)}` : "/space/orrery",
      { baseUrl },
    ),
  getLeoCongestion: (forceRefresh = false, baseUrl) =>
    requestJson(`/space/congestion?force_refresh=${forceRefresh ? "true" : "false"}`, { baseUrl }),
  getOrbitalDecay: ({ altitude_km = 420, ballistic_coeff = 50, drag_density_scale = 1.0 } = {}, baseUrl) => {
    const qs = new URLSearchParams({
      altitude_km: String(altitude_km),
      ballistic_coeff: String(ballistic_coeff),
      drag_density_scale: String(drag_density_scale),
    });
    return requestJson(`/space/decay?${qs.toString()}`, { baseUrl });
  },
  getOverheadPasses: (
    { lat = 28.6139, lon = 77.209, norad_id = 25544, hours = 48, min_elevation = 10 } = {},
    baseUrl,
  ) => {
    const qs = new URLSearchParams({
      lat: String(lat),
      lon: String(lon),
      norad_id: String(norad_id),
      hours: String(hours),
      min_elevation: String(min_elevation),
    });
    return requestJson(`/space/passes?${qs.toString()}`, { baseUrl });
  },
  askAi: (prompt, context, baseUrl) =>
    requestJson("/ai/help", { method: "POST", body: { prompt, context }, baseUrl }),
};

export function formatDistance(meters) {
  if (meters === null || meters === undefined || !Number.isFinite(Number(meters))) {
    return "—";
  }
  const m = Number(meters);
  if (Math.abs(m) >= 1000) {
    return `${(m / 1000).toLocaleString(undefined, { maximumFractionDigits: 2 })} km`;
  }
  return `${m.toLocaleString(undefined, { maximumFractionDigits: 1 })} m`;
}

export function formatProbability(p) {
  if (p === null || p === undefined || !Number.isFinite(Number(p))) return "—";
  const val = Number(p);
  if (val === 0) return "0";
  if (val < 1e-4) return val.toExponential(2);
  if (val >= 0.01) return `${(val * 100).toFixed(2)}%`;
  return val.toFixed(6);
}

export function formatSpeed(ms) {
  if (ms === null || ms === undefined || !Number.isFinite(Number(ms))) return "—";
  const val = Number(ms);
  if (Math.abs(val) >= 1000) return `${(val / 1000).toFixed(2)} km/s`;
  return `${val.toFixed(1)} m/s`;
}

export function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || !Number.isFinite(Number(seconds))) return "—";
  const s = Math.max(0, Math.round(Number(seconds)));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `T+${h}h ${String(m).padStart(2, "0")}m`;
  if (m > 0) return `T+${m}m ${String(rem).padStart(2, "0")}s`;
  return `T+${rem}s`;
}

export function formatCountdown(seconds) {
  if (seconds === null || seconds === undefined || !Number.isFinite(Number(seconds))) return "TBD";
  const s = Math.round(Number(seconds));
  const prefix = s < 0 ? "T+" : "T−";
  const abs = Math.abs(s);
  const d = Math.floor(abs / 86400);
  const h = Math.floor((abs % 86400) / 3600);
  const m = Math.floor((abs % 3600) / 60);
  const sec = abs % 60;
  if (d > 0) return `${prefix}${d}d ${String(h).padStart(2, "0")}h ${String(m).padStart(2, "0")}m`;
  return `${prefix}${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
}

export function formatUtcShort(iso) {
  if (!iso) return "—";
  try {
    const d = new Date(iso);
    return d.toISOString().replace("T", " ").slice(0, 19) + " UTC";
  } catch {
    return String(iso);
  }
}

export function threatBadgeClasses(level) {
  switch (String(level || "").toUpperCase()) {
    case "CRITICAL":
      return "border-rose-500/30 bg-rose-500/10 text-rose-300";
    case "WARNING":
      return "border-amber-500/30 bg-amber-500/10 text-amber-300";
    case "WATCH":
      return "border-sky-500/30 bg-sky-500/10 text-sky-300";
    default:
      return "border-emerald-500/25 bg-emerald-500/10 text-emerald-300";
  }
}
