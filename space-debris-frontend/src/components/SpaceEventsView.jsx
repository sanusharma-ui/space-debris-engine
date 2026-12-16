import React, { useEffect, useState } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Cell,
  ReferenceLine,
} from "recharts";
import {
  AlertTriangle,
  Calendar,
  ExternalLink,
  Flame,
  Image as ImageIcon,
  RefreshCw,
  Rocket,
  Sun,
  Wind,
} from "lucide-react";

import { formatCountdown } from "../lib/api";
import { InfoTip } from "./InfoTip";
import { CongestionAnalyzer } from "./CongestionAnalyzer";

function kpBarColor(kp) {
  if (kp >= 6) return "#f43f5e";
  if (kp >= 5) return "#f59e0b";
  if (kp >= 4) return "#38bdf8";
  return "#52525b";
}

export function SpaceEventsView({ weather, eventsData, apiBase, loading, plainMode = false, onRefresh }) {
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    const id = setInterval(() => setNowMs(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);

  const fetchMs = eventsData?.fetched_at_utc
    ? Date.parse(eventsData.fetched_at_utc)
    : nowMs;
  const tickOffsetS = Number.isFinite(fetchMs)
    ? Math.max(0, Math.floor((nowMs - fetchMs) / 1000))
    : 0;

  const kpSeries = (weather?.kp_history_24 || []).map((pt) => ({
    time: String(pt.time_utc || "").slice(11, 16) || pt.time_utc,
    kp: Number(pt.kp),
  }));

  const launches = eventsData?.launches?.items || [];
  const events = eventsData?.events?.items || [];
  const asteroids = eventsData?.asteroids?.items || [];
  const apod = eventsData?.apod;
  const drag = weather?.leo_drag_model;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="text-xs font-medium text-zinc-400">
            NOAA SWPC · Launch Library 2 · NASA NeoWs · NASA APOD
          </p>
          <h2 className="mt-1 text-xl font-semibold tracking-tight text-zinc-50 sm:text-2xl">
            Space Weather &amp; Live Events
          </h2>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex h-9 items-center gap-2 rounded-lg border border-white/10 bg-zinc-900 px-3.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh Live Feeds
        </button>
      </div>

      {/* Live NOAA Space Weather & Engine-2 Thermospheric Drag Tie-In */}
      <section className="rounded-xl border border-white/8 bg-[#111114] p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/8 pb-3">
          <div>
            <h3 className="text-sm font-medium text-zinc-100">
              Solar &amp; Geomagnetic Conditions (NOAA SWPC)
            </h3>
            <p className="text-xs text-zinc-400">
              Directly modulates Engine-2 LEO atmospheric drag density during Live Scans
            </p>
          </div>
          {weather && (
            <span className="rounded-md border border-white/10 bg-zinc-900 px-2.5 py-1 font-mono text-xs text-zinc-300">
              {weather.geomagnetic_scale} · {weather.geomagnetic_status}
            </span>
          )}
        </div>

        {plainMode && weather && (
          <div className="mt-3 rounded-lg border border-sky-400/20 bg-sky-500/[0.05] px-3.5 py-2 text-xs text-zinc-200">
            <strong className="font-medium text-sky-300">In plain English:</strong>{" "}
            {Number(weather.kp_index) >= 5
              ? `A geomagnetic solar storm (${weather.geomagnetic_scale}) is active right now — Earth's upper atmosphere is puffed up ${Number(drag?.drag_density_scale || 1).toFixed(2)}× denser than quiet conditions, increasing drag on low satellites.`
              : `Space weather is calm right now (${weather.geomagnetic_scale}, Kp ${weather.kp_index}). Low-orbit satellites are experiencing steady, predictable atmospheric drag (${Number(drag?.drag_density_scale || 1).toFixed(2)}× baseline).`}
          </div>
        )}

        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* 4 Live Weather KPIs */}
          <div className="grid grid-cols-2 gap-3 lg:col-span-5">
            <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-3.5">
              <div className="flex items-center justify-between text-[11px] text-zinc-500">
                <span className="inline-flex items-center gap-1">
                  Planetary Kp
                  <InfoTip title="Kp-Index (0–9)" text="Measures disturbances in Earth's magnetic field caused by solar wind. Values of 5 or higher mean a geomagnetic storm." align="left" />
                </span>
                <Flame className="h-3.5 w-3.5" />
              </div>
              <div className="mt-1.5 font-mono text-2xl font-semibold text-zinc-50 tabular-nums">
                {weather?.kp_index ?? "—"}
              </div>
              <div className="mt-0.5 text-[11px] text-zinc-500">Storm threshold ≥ 5.0</div>
            </div>

            <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-3.5">
              <div className="flex items-center justify-between text-[11px] text-zinc-500">
                <span>Solar Flux F10.7</span>
                <Sun className="h-3.5 w-3.5" />
              </div>
              <div className="mt-1.5 font-mono text-2xl font-semibold text-zinc-50 tabular-nums">
                {weather?.solar_flux_f107_sfu ?? "—"}
              </div>
              <div className="mt-0.5 text-[11px] text-zinc-500">sfu (10.7 cm EUV)</div>
            </div>

            <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-3.5">
              <div className="flex items-center justify-between text-[11px] text-zinc-500">
                <span>Solar Wind</span>
                <Wind className="h-3.5 w-3.5" />
              </div>
              <div className="mt-1.5 font-mono text-2xl font-semibold text-zinc-50 tabular-nums">
                {weather?.solar_wind_kms != null ? `${weather.solar_wind_kms}` : "—"}
              </div>
              <div className="mt-0.5 text-[11px] text-zinc-500">km/s plasma speed</div>
            </div>

            <div className="rounded-lg border border-sky-400/20 bg-sky-500/[0.06] p-3.5">
              <div className="inline-flex items-center gap-1 text-[11px] text-sky-300/80">
                Engine-2 Drag Scale
                <InfoTip title="Atmospheric Drag Multiplier" text="How much denser Earth's upper atmosphere is right now compared to quiet solar conditions. Higher drag slows satellites down faster." align="right" />
              </div>
              <div className="mt-1.5 font-mono text-2xl font-semibold text-sky-200 tabular-nums">
                {drag ? `${Number(drag.drag_density_scale).toFixed(2)}×` : "1.00×"}
              </div>
              <div className="mt-0.5 truncate text-[11px] text-sky-300/70">
                {drag?.impact_level?.replaceAll("_", " ") || "NOMINAL"}
              </div>
            </div>
          </div>

          {/* 24-Point Kp History Chart */}
          <div className="flex flex-col justify-between rounded-lg border border-white/8 bg-zinc-950/75 p-3.5 lg:col-span-7">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-medium text-zinc-300">Recent Planetary Kp-Index Trend</span>
              <span className="font-mono text-[11px] text-zinc-500">
                {weather?.freshness === "live_network" || weather?.freshness === "live_cache"
                  ? "Live NOAA SWPC"
                  : "Quiet Baseline Fallback"}
              </span>
            </div>

            {kpSeries.length > 0 ? (
              <div className="h-[155px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={kpSeries} margin={{ top: 8, right: 8, left: -24, bottom: 0 }}>
                    <XAxis
                      dataKey="time"
                      tick={{ fill: "#71717a", fontSize: 10 }}
                      axisLine={{ stroke: "rgba(255,255,255,0.08)" }}
                      tickLine={false}
                      interval="preserveStartEnd"
                    />
                    <YAxis
                      domain={[0, 9]}
                      ticks={[0, 3, 5, 7, 9]}
                      tick={{ fill: "#71717a", fontSize: 10 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      cursor={{ fill: "rgba(255,255,255,0.04)" }}
                      contentStyle={{
                        backgroundColor: "#141418",
                        border: "1px solid rgba(255,255,255,0.1)",
                        borderRadius: "8px",
                        fontSize: "12px",
                        color: "#f4f4f5",
                      }}
                    />
                    <ReferenceLine y={5} stroke="rgba(245,158,11,0.45)" strokeDasharray="3 3" />
                    <Bar dataKey="kp" radius={[3, 3, 0, 0]}>
                      {kpSeries.map((entry, idx) => (
                        <Cell key={idx} fill={kpBarColor(entry.kp)} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex h-[155px] items-center justify-center text-xs text-zinc-500">
                Live Kp series loads when backend reaches NOAA SWPC.
              </div>
            )}

            {drag?.advisory && (
              <p className="mt-2 border-t border-white/6 pt-2 text-xs text-zinc-400">
                {drag.advisory}
              </p>
            )}
          </div>
        </div>
      </section>

      {/* NASA ODPO LEO Congestion & Kessler Shell Analyzer + Decay Calculator */}
      <CongestionAnalyzer
        apiBase={apiBase}
        liveDragScale={drag?.drag_density_scale ?? 1.0}
        plainMode={plainMode}
      />

      {/* Upcoming Rocket Launches + Space Events */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Upcoming Launches */}
        <section className="rounded-xl border border-white/8 bg-[#111114] p-4 sm:p-5 xl:col-span-7">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Rocket className="h-4 w-4 text-zinc-400" />
              <h3 className="text-sm font-medium text-zinc-100">Upcoming Rocket Launches</h3>
            </div>
            <span className="text-xs text-zinc-500">Launch Library 2</span>
          </div>

          {launches.length > 0 ? (
            <div className="divide-y divide-white/6">
              {launches.map((l) => {
                const liveCountdown =
                  l.countdown_s != null ? l.countdown_s - tickOffsetS : null;
                return (
                  <div
                    key={l.id || l.name}
                    className="flex flex-col gap-1.5 py-3 first:pt-0 last:pb-0 sm:flex-row sm:items-center sm:justify-between"
                  >
                    <div className="min-w-0">
                      <div className="truncate text-sm font-medium text-zinc-100">{l.name}</div>
                      <div className="mt-0.5 flex flex-wrap items-center gap-x-2 text-xs text-zinc-400">
                        <span>{l.provider || "Provider TBD"}</span>
                        {l.orbit && (
                          <>
                            <span className="text-zinc-600">·</span>
                            <span>{l.orbit}</span>
                          </>
                        )}
                        {l.location && (
                          <>
                            <span className="text-zinc-600">·</span>
                            <span className="truncate">{l.location}</span>
                          </>
                        )}
                      </div>
                    </div>

                    <div className="flex shrink-0 items-center gap-2 sm:flex-col sm:items-end sm:gap-1">
                      <span className="font-mono text-xs font-medium text-sky-300 tabular-nums">
                        {formatCountdown(liveCountdown)}
                      </span>
                      <span className="rounded border border-white/10 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
                        {l.status || "Scheduled"}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <p className="py-8 text-center text-xs text-zinc-500">
              No launch schedule loaded yet. Click Refresh Live Feeds when online.
            </p>
          )}
        </section>

        {/* Upcoming Space Events (EVAs, Dockings, Milestones) */}
        <section className="rounded-xl border border-white/8 bg-[#111114] p-4 sm:p-5 xl:col-span-5">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Calendar className="h-4 w-4 text-zinc-400" />
              <h3 className="text-sm font-medium text-zinc-100">Spaceflight Events</h3>
            </div>
            <span className="text-xs text-zinc-500">EVAs · Dockings</span>
          </div>

          {events.length > 0 ? (
            <div className="space-y-3">
              {events.map((ev) => (
                <div
                  key={ev.id || ev.name}
                  className="rounded-lg border border-white/8 bg-zinc-950/70 p-3"
                >
                  <div className="flex items-start justify-between gap-2">
                    <h4 className="text-xs font-semibold text-zinc-100">{ev.name}</h4>
                    {ev.type && (
                      <span className="shrink-0 rounded border border-white/10 bg-zinc-900 px-1.5 py-0.5 text-[10px] text-zinc-300">
                        {ev.type}
                      </span>
                    )}
                  </div>
                  {ev.description && (
                    <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-zinc-400">
                      {ev.description}
                    </p>
                  )}
                  <div className="mt-2 flex items-center justify-between font-mono text-[11px] text-zinc-500 tabular-nums">
                    <span>
                      {ev.countdown_s != null ? formatCountdown(ev.countdown_s - tickOffsetS) : "Scheduled"}
                    </span>
                    {ev.news_url && (
                      <a
                        href={ev.news_url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 font-sans text-zinc-300 hover:text-white"
                      >
                        Details <ExternalLink className="h-3 w-3" />
                      </a>
                    )}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="py-8 text-center text-xs text-zinc-500">
              No upcoming events loaded yet.
            </p>
          )}
        </section>
      </div>

      {/* Near-Earth Asteroids (NASA NeoWs) Responsive Table */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-medium text-zinc-100">
              Near-Earth Asteroids (Next 5 Days · NASA NeoWs)
            </h3>
            <p className="text-xs text-zinc-500">
              Sorted by closest Earth miss distance in kilometers and Lunar Distances (LD)
            </p>
          </div>
          {eventsData?.asteroids && (
            <span className="font-mono text-xs text-zinc-400 tabular-nums">
              {eventsData.asteroids.total_detected} tracked · {eventsData.asteroids.hazardous_count} PHA
            </span>
          )}
        </div>

        {asteroids.length > 0 ? (
          <div
            tabIndex={0}
            role="region"
            aria-label="Near-Earth Asteroids close approaches"
            className="sl-table-wrap sl-scroller"
          >
            <table className="sl-table">
              <thead>
                <tr>
                  <th>Designation</th>
                  <th>Close Approach</th>
                  <th>Miss Distance</th>
                  <th>Lunar Dist.</th>
                  <th>Diameter</th>
                  <th>Rel. Speed</th>
                  <th>Hazard</th>
                </tr>
              </thead>
              <tbody>
                {asteroids.map((a) => (
                  <tr key={a.id || a.name}>
                    <th scope="row">{a.name}</th>
                    <td data-label="Close Approach" className="font-mono text-zinc-400 tabular-nums">
                      {a.close_approach_date}
                    </td>
                    <td data-label="Miss Distance" className="font-mono text-zinc-100 tabular-nums">
                      {a.miss_distance_km != null
                        ? `${Math.round(a.miss_distance_km).toLocaleString()} km`
                        : "—"}
                    </td>
                    <td data-label="Lunar Dist." className="font-mono text-sky-300 tabular-nums">
                      {a.miss_distance_lunar != null ? `${a.miss_distance_lunar} LD` : "—"}
                    </td>
                    <td data-label="Diameter" className="font-mono text-zinc-300 tabular-nums">
                      {a.diameter_min_m}–{a.diameter_max_m} m
                    </td>
                    <td data-label="Rel. Speed" className="font-mono text-zinc-300 tabular-nums">
                      {a.relative_velocity_kms} km/s
                    </td>
                    <td data-label="Hazard">
                      {a.is_potentially_hazardous ? (
                        <span className="inline-flex items-center gap-1 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 font-mono text-[11px] text-amber-300">
                          <AlertTriangle className="h-3 w-3" /> PHA
                        </span>
                      ) : (
                        <span className="rounded border border-white/8 bg-zinc-900 px-2 py-0.5 font-mono text-[11px] text-zinc-400">
                          Routine
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="rounded-xl border border-dashed border-white/10 bg-[#111114]/60 p-6 text-center text-xs text-zinc-500">
            NASA NeoWs asteroid feed will populate when online.
          </div>
        )}
      </section>

      {/* NASA Astronomy Picture of the Day (APOD) */}
      {apod && (
        <section className="overflow-hidden rounded-xl border border-white/8 bg-[#111114]">
          <div className="grid grid-cols-1 lg:grid-cols-12">
            {apod.media_type === "image" && apod.url ? (
              <div className="relative min-h-[240px] bg-zinc-950 lg:col-span-5">
                <img
                  src={apod.url}
                  alt={apod.title || "NASA Astronomy Picture of the Day"}
                  loading="lazy"
                  className="h-full w-full object-cover"
                />
              </div>
            ) : (
              <div className="flex min-h-[200px] items-center justify-center bg-zinc-950 text-zinc-500 lg:col-span-5">
                <ImageIcon className="h-8 w-8" />
              </div>
            )}
            <div className="flex flex-col justify-between p-5 lg:col-span-7">
              <div>
                <div className="flex items-center justify-between text-xs text-zinc-400">
                  <span>NASA Astronomy Picture of the Day</span>
                  <span className="font-mono">{apod.date}</span>
                </div>
                <h3 className="mt-1.5 text-lg font-semibold text-zinc-50">{apod.title}</h3>
                <p className="mt-2.5 text-xs leading-relaxed text-zinc-400 line-clamp-6">
                  {apod.explanation}
                </p>
              </div>
              <div className="mt-4 flex items-center justify-between border-t border-white/8 pt-3 text-xs text-zinc-500">
                <span>{apod.copyright ? `© ${apod.copyright}` : "Public Domain / NASA"}</span>
                {apod.hdurl && (
                  <a
                    href={apod.hdurl}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 font-medium text-zinc-200 hover:text-white"
                  >
                    Open HD <ExternalLink className="h-3.5 w-3.5" />
                  </a>
                )}
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
