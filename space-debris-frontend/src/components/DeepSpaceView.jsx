import React, { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  Compass,
  Radio,
  RefreshCw,
} from "lucide-react";

import { DsnLivePanel } from "./DsnLivePanel";
import { PassPredictorCard } from "./PassPredictorCard";

const C_LIGHT_KMS = 299792.458;
const AU_KM = 149597870.7;

function formatLightTime(seconds) {
  const sec = Math.max(0, Math.round(seconds));
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m ${String(s).padStart(2, "0")}s`;
  if (m > 0) return `${m}m ${String(s).padStart(2, "0")}s`;
  return `${seconds.toFixed(2)}s`;
}

/**
 * Clean minimalist equirectangular world graticule plotting the real SGP4 ISS
 * 92-minute future ground track (handles antimeridian wrap cleanly without horizontal streaks).
 */
function IssGroundTrackMap({ iss }) {
  const track = iss?.ground_track || [];
  const geo = iss?.geodetic;

  const project = (lat, lon) => ({
    x: ((lon + 180) / 360) * 720,
    y: ((90 - lat) / 180) * 320,
  });

  // Break polyline cleanly across +/-180 deg longitude wrap
  const segments = [];
  let current = [];
  for (let i = 0; i < track.length; i++) {
    const pt = track[i];
    if (i > 0 && Math.abs(pt.longitude_deg - track[i - 1].longitude_deg) > 180) {
      if (current.length > 1) segments.push(current);
      current = [];
    }
    current.push(project(pt.latitude_deg, pt.longitude_deg));
  }
  if (current.length > 1) segments.push(current);

  const nowPos = geo ? project(geo.latitude_deg, geo.longitude_deg) : null;

  return (
    <div className="rounded-xl border border-white/8 bg-[#111114] overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/8 px-4 py-3">
        <div>
          <h3 className="text-sm font-medium text-zinc-100">
            International Space Station · Live SGP4 Ground Track
          </h3>
          <p className="text-xs text-zinc-400">
            {iss
              ? `Next 92-minute orbit propagated from live CelesTrak TLE (${iss.freshness || "live"})`
              : "Connect to backend to stream live ISS orbital ground track"}
          </p>
        </div>
        {geo && (
          <div className="flex items-center gap-3 font-mono text-xs text-zinc-300 tabular-nums">
            <span>
              {geo.latitude_deg >= 0 ? `${geo.latitude_deg.toFixed(2)}° N` : `${Math.abs(geo.latitude_deg).toFixed(2)}° S`}
            </span>
            <span>
              {geo.longitude_deg >= 0 ? `${geo.longitude_deg.toFixed(2)}° E` : `${Math.abs(geo.longitude_deg).toFixed(2)}° W`}
            </span>
            <span className="text-sky-300">{geo.altitude_km.toFixed(1)} km</span>
          </div>
        )}
      </div>

      <div className="bg-[#0b0b0e] p-3">
        <svg
          viewBox="0 0 720 320"
          className="h-auto w-full rounded-lg border border-white/6 bg-[#0d0e12]"
          role="img"
          aria-label="ISS live orbital ground track across Earth latitude and longitude grid"
        >
          {/* Latitude lines */}
          {[-60, -30, 0, 30, 60].map((lat) => {
            const y = ((90 - lat) / 180) * 320;
            return (
              <g key={`lat-${lat}`}>
                <line
                  x1={0}
                  y1={y}
                  x2={720}
                  y2={y}
                  stroke={lat === 0 ? "rgba(255,255,255,0.14)" : "rgba(255,255,255,0.06)"}
                  strokeWidth={lat === 0 ? 1 : 0.75}
                />
                <text x={8} y={y - 4} fill="#71717a" fontSize="9" fontFamily="monospace">
                  {lat === 0 ? "EQ" : `${lat > 0 ? "+" : ""}${lat}°`}
                </text>
              </g>
            );
          })}

          {/* Longitude lines */}
          {[-120, -60, 0, 60, 120].map((lon) => {
            const x = ((lon + 180) / 360) * 720;
            return (
              <g key={`lon-${lon}`}>
                <line
                  x1={x}
                  y1={0}
                  x2={x}
                  y2={320}
                  stroke={lon === 0 ? "rgba(255,255,255,0.12)" : "rgba(255,255,255,0.05)"}
                  strokeWidth={0.75}
                />
                <text x={x + 4} y={312} fill="#71717a" fontSize="9" fontFamily="monospace">
                  {lon === 0 ? "0°" : `${lon > 0 ? "+" : ""}${lon}°`}
                </text>
              </g>
            );
          })}

          {/* Inclination bounds (+/-51.64 deg) */}
          {[51.64, -51.64].map((inc) => {
            const y = ((90 - inc) / 180) * 320;
            return (
              <line
                key={`inc-${inc}`}
                x1={0}
                y1={y}
                x2={720}
                y2={y}
                stroke="rgba(56,189,248,0.14)"
                strokeDasharray="4 4"
                strokeWidth={0.8}
              />
            );
          })}

          {/* Propagated ground track polyline segments */}
          {segments.map((seg, idx) => (
            <polyline
              key={idx}
              fill="none"
              stroke="#38bdf8"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={seg.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ")}
            />
          ))}

          {/* Current live ISS sub-satellite marker */}
          {nowPos && (
            <g>
              <circle cx={nowPos.x} cy={nowPos.y} r="10" fill="rgba(56,189,248,0.18)" />
              <circle cx={nowPos.x} cy={nowPos.y} r="4.5" fill="#38bdf8" stroke="#fafafa" strokeWidth="1.5" />
              <text
                x={Math.min(640, nowPos.x + 12)}
                y={Math.max(18, nowPos.y - 8)}
                fill="#e0f2fe"
                fontSize="11"
                fontWeight="600"
                fontFamily="monospace"
              >
                ISS
              </text>
            </g>
          )}
        </svg>
      </div>

      {iss?.orbital_elements && (
        <div className="grid grid-cols-2 gap-2 border-t border-white/8 px-4 py-3 text-xs sm:grid-cols-4 font-mono tabular-nums">
          <div>
            <div className="text-[10px] uppercase text-zinc-500">Speed</div>
            <div className="mt-0.5 text-zinc-100">{iss.orbital_elements.speed_kms?.toFixed(2)} km/s</div>
          </div>
          <div>
            <div className="text-[10px] uppercase text-zinc-500">Inclination</div>
            <div className="mt-0.5 text-zinc-100">{iss.orbital_elements.inclination_deg?.toFixed(2)}°</div>
          </div>
          <div>
            <div className="text-[10px] uppercase text-zinc-500">Period</div>
            <div className="mt-0.5 text-zinc-100">{iss.orbital_elements.period_min?.toFixed(1)} min</div>
          </div>
          <div>
            <div className="text-[10px] uppercase text-zinc-500">Perigee / Apogee</div>
            <div className="mt-0.5 text-zinc-100">
              {iss.orbital_elements.perigee_alt_km?.toFixed(0)} / {iss.orbital_elements.apogee_alt_km?.toFixed(0)} km
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export function DeepSpaceView({
  missionsData,
  dsnData,
  apiBase,
  loading,
  dsnLoading,
  onRefresh,
  onRefreshDsn,
}) {
  // Live 1-second wall-clock tick so Voyager 1/2 distances & light times smoothly increment
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    const id = setInterval(() => setNowMs(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);

  const fetchMs = missionsData?.generated_at_utc
    ? Date.parse(missionsData.generated_at_utc)
    : nowMs;
  const elapsedSinceFetchS = Number.isFinite(fetchMs)
    ? Math.max(0, Math.floor((nowMs - fetchMs) / 1000))
    : 0;

  const missions = missionsData?.missions || [];
  const voyagers = missions.filter((m) => m.id === "voyager-1" || m.id === "voyager-2");
  const others = missions.filter((m) => m.id !== "voyager-1" && m.id !== "voyager-2");
  const iss = missionsData?.iss;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="text-xs font-medium text-zinc-400">
            Interstellar &amp; Heliocentric Telemetry · Live Earth-Orbit Ephemeris
          </p>
          <h2 className="mt-1 text-xl font-semibold tracking-tight text-zinc-50 sm:text-2xl">
            Deep Space &amp; Iconic Missions
          </h2>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex h-9 items-center gap-2 rounded-lg border border-white/10 bg-zinc-900 px-3.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh Ephemeris
        </button>
      </div>

      {/* Voyager 1 & Voyager 2 Spotlight Cards */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {voyagers.map((probe, idx) => {
          const t = probe.telemetry || {};
          const speed = Number(t.heliocentric_speed_kms || 0);
          const liveSunKm = Number(t.sun_distance_km || 0) + speed * elapsedSinceFetchS;
          const liveEarthKm = Number(t.earth_distance_km || 0) + speed * elapsedSinceFetchS;
          const liveEarthAu = liveEarthKm / AU_KM;
          const liveOneWayS = liveEarthKm / C_LIGHT_KMS;
          const liveRoundTripS = 2 * liveOneWayS;
          const lightDayPct = t.progress_to_one_light_day_pct ?? 0;

          return (
            <motion.article
              key={probe.id}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.3, delay: idx * 0.06 }}
              className="flex flex-col justify-between rounded-xl border border-white/8 bg-[#111114] p-5"
            >
              <div className="space-y-4">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <h3 className="text-lg font-semibold text-zinc-50">{probe.name}</h3>
                      <span className="rounded-md border border-emerald-500/25 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                        Active
                      </span>
                    </div>
                    <p className="mt-0.5 text-xs text-zinc-400">
                      {probe.agency} · {probe.region}
                    </p>
                  </div>
                  <div className="text-right font-mono text-xs text-zinc-400 tabular-nums">
                    <div>MET {probe.mission_elapsed?.years} yrs</div>
                    <div className="text-[11px] text-zinc-500">
                      {probe.mission_elapsed?.days?.toLocaleString()} days
                    </div>
                  </div>
                </div>

                {/* Live Ticking Distance & Light-Time Telemetry */}
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                  <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-3.5">
                    <div className="flex items-center justify-between text-[11px] text-zinc-500">
                      <span>Distance from Earth</span>
                      <Compass className="h-3.5 w-3.5" />
                    </div>
                    <div className="mt-1.5 font-mono text-lg font-semibold text-zinc-50 tabular-nums">
                      {Math.round(liveEarthKm).toLocaleString()} km
                    </div>
                    <div className="mt-0.5 font-mono text-xs text-sky-300 tabular-nums">
                      {liveEarthAu.toFixed(4)} AU · Sun {(liveSunKm / AU_KM).toFixed(3)} AU
                    </div>
                  </div>

                  <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-3.5">
                    <div className="flex items-center justify-between text-[11px] text-zinc-500">
                      <span>One-Way Light Time</span>
                      <Radio className="h-3.5 w-3.5" />
                    </div>
                    <div className="mt-1.5 font-mono text-lg font-semibold text-zinc-50 tabular-nums">
                      {formatLightTime(liveOneWayS)}
                    </div>
                    <div className="mt-0.5 font-mono text-xs text-zinc-400 tabular-nums">
                      Round-trip {formatLightTime(liveRoundTripS)} · {speed.toFixed(2)} km/s
                    </div>
                  </div>
                </div>

                {/* 1 Light-Day Milestone Bar (Voyager 1 is right on this historic threshold!) */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-400">Progress to 1 Light-Day (~173.14 AU)</span>
                    <span className="font-mono font-medium text-zinc-200 tabular-nums">
                      {lightDayPct.toFixed(2)}%
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                    <div
                      className="h-full rounded-full bg-sky-400 transition-all duration-500"
                      style={{ width: `${Math.min(100, lightDayPct)}%` }}
                    />
                  </div>
                </div>

                {/* Active Science Instruments */}
                <div>
                  <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                    Active Instruments · {probe.power_source}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {(probe.active_instruments || []).map((inst) => (
                      <span
                        key={inst}
                        className="rounded-md border border-white/8 bg-zinc-900 px-2 py-0.5 text-[11px] text-zinc-300"
                      >
                        {inst}
                      </span>
                    ))}
                  </div>
                </div>

                {/* Highlights */}
                <ul className="space-y-1 border-t border-white/6 pt-3 text-xs text-zinc-400">
                  {(probe.highlights || []).map((h) => (
                    <li key={h} className="flex items-start gap-2">
                      <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-zinc-500" />
                      <span>{h}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="mt-4 border-t border-white/6 pt-2.5 font-mono text-[10px] text-zinc-500">
                Ephemeris: {t.ephemeris_source}
              </div>
            </motion.article>
          );
        })}
      </div>

      {/* Other Iconic Missions (JWST, New Horizons, Parker Solar Probe) */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {others.map((m, idx) => {
          const t = m.telemetry || {};
          return (
            <motion.article
              key={m.id}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.28, delay: 0.1 + idx * 0.05 }}
              className="flex flex-col justify-between rounded-xl border border-white/8 bg-[#111114] p-4"
            >
              <div className="space-y-3">
                <div>
                  <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                    {m.category}
                  </span>
                  <h3 className="mt-0.5 text-base font-semibold text-zinc-100">{m.name}</h3>
                  <p className="text-xs text-zinc-400">{m.region}</p>
                </div>

                <div className="grid grid-cols-2 gap-2 rounded-lg border border-white/8 bg-zinc-950/70 p-2.5 font-mono text-xs tabular-nums">
                  <div>
                    <div className="text-[10px] uppercase text-zinc-500">From Earth</div>
                    <div className="mt-0.5 text-zinc-100">
                      {t.earth_distance_au >= 0.5
                        ? `${Number(t.earth_distance_au).toFixed(3)} AU`
                        : `${Math.round(Number(t.earth_distance_km || 0)).toLocaleString()} km`}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] uppercase text-zinc-500">Light Time</div>
                    <div className="mt-0.5 text-zinc-100">{t.one_way_light_time_str || "—"}</div>
                  </div>
                  <div>
                    <div className="text-[10px] uppercase text-zinc-500">Helio Speed</div>
                    <div className="mt-0.5 text-sky-300">{t.heliocentric_speed_kms} km/s</div>
                  </div>
                  <div>
                    <div className="text-[10px] uppercase text-zinc-500">Mission Age</div>
                    <div className="mt-0.5 text-zinc-300">{m.mission_elapsed?.years} yrs</div>
                  </div>
                </div>

                <ul className="space-y-1 text-xs text-zinc-400">
                  {(m.highlights || []).slice(0, 2).map((h) => (
                    <li key={h} className="flex items-start gap-2">
                      <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-zinc-600" />
                      <span>{h}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </motion.article>
          );
        })}
      </div>

      {/* Live NASA Deep Space Network (DSN) Antenna Links */}
      <DsnLivePanel dsn={dsnData} loading={dsnLoading} onRefresh={onRefreshDsn} />

      {/* Live ISS Ground Track Map */}
      <IssGroundTrackMap iss={iss} />

      {/* Overhead Pass Predictor ("Spot the ISS Over My City") */}
      <PassPredictorCard apiBase={apiBase} />
    </div>
  );
}
