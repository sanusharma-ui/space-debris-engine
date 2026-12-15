import React, { useCallback, useEffect, useState } from "react";
import { Compass, Eye, Loader2, LocateFixed, MapPin } from "lucide-react";
import { api, formatCountdown } from "../lib/api";

const CITIES = [
  { name: "New Delhi", lat: 28.6139, lon: 77.209 },
  { name: "Mumbai", lat: 19.076, lon: 72.8777 },
  { name: "Bengaluru", lat: 12.9716, lon: 77.5946 },
  { name: "New York", lat: 40.7128, lon: -74.006 },
  { name: "London", lat: 51.5074, lon: -0.1278 },
  { name: "Tokyo", lat: 35.6762, lon: 139.6503 },
];

const TARGET_SATS = [
  { norad: 25544, label: "ISS (Zarya)" },
  { norad: 48274, label: "Tiangong (CSS)" },
  { norad: 20580, label: "Hubble (HST)" },
];

function SkyDomePlot({ pass }) {
  const size = 190;
  const cx = size / 2;
  const cy = size / 2;
  const rMax = 74;

  const project = (azDeg, elDeg) => {
    const r = ((90 - Math.max(0, Math.min(90, elDeg))) / 90) * rMax;
    const rad = ((azDeg - 90) * Math.PI) / 180;
    return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
  };

  const pts = (pass?.sky_arc || []).map((p) => project(p.az_deg, p.el_deg));
  const startPt = pts[0];
  const endPt = pts[pts.length - 1];

  return (
    <div className="flex flex-col items-center rounded-lg border border-white/8 bg-[#0b0b0e] p-3">
      <div className="mb-1 text-[11px] font-medium text-zinc-400">
        Local Sky Dome · {pass ? `${pass.rise_compass} → ${pass.set_compass}` : "Select pass"}
      </div>
      <svg
        viewBox={`0 0 ${size} ${size}`}
        className="h-[180px] w-[180px]"
        role="img"
        aria-label="Polar sky dome compass showing overhead satellite trajectory arc"
      >
        {/* Horizon (0°), 30°, 60° elevation rings */}
        {[rMax, rMax * (2 / 3), rMax * (1 / 3)].map((r, i) => (
          <circle
            key={i}
            cx={cx}
            cy={cy}
            r={r}
            fill="none"
            stroke={i === 0 ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.06)"}
            strokeDasharray={i === 0 ? undefined : "2 3"}
            strokeWidth="1"
          />
        ))}
        <line x1={cx - rMax} y1={cy} x2={cx + rMax} y2={cy} stroke="rgba(255,255,255,0.07)" />
        <line x1={cx} y1={cy - rMax} x2={cx} y2={cy + rMax} stroke="rgba(255,255,255,0.07)" />

        {/* Compass labels */}
        <text x={cx} y={13} textAnchor="middle" fill="#a1a1aa" fontSize="10" fontFamily="monospace">
          N
        </text>
        <text x={cx} y={size - 5} textAnchor="middle" fill="#71717a" fontSize="10" fontFamily="monospace">
          S
        </text>
        <text x={size - 9} y={cy + 3} textAnchor="middle" fill="#71717a" fontSize="10" fontFamily="monospace">
          E
        </text>
        <text x={9} y={cy + 3} textAnchor="middle" fill="#71717a" fontSize="10" fontFamily="monospace">
          W
        </text>

        {/* Pass arc */}
        {pts.length > 1 && (
          <>
            <polyline
              fill="none"
              stroke={pass.is_visible ? "#10b981" : "#38bdf8"}
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ")}
            />
            {startPt && <circle cx={startPt.x} cy={startPt.y} r="3" fill="#fafafa" />}
            {endPt && <circle cx={endPt.x} cy={endPt.y} r="3" fill="#71717a" />}
          </>
        )}
      </svg>
      {pass && (
        <div className="mt-1 font-mono text-[11px] text-zinc-400 tabular-nums">
          Peak {pass.max_elevation_deg}° ({pass.peak_compass}) · {Math.round(pass.duration_s / 60)}m {pass.duration_s % 60}s
        </div>
      )}
    </div>
  );
}

export function PassPredictorCard({ apiBase }) {
  const [cityName, setCityName] = useState("New Delhi");
  const [lat, setLat] = useState(28.6139);
  const [lon, setLon] = useState(77.209);
  const [noradId, setNoradId] = useState(25544);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [selectedIdx, setSelectedIdx] = useState(0);

  const loadPasses = useCallback(
    async (la, lo, nid) => {
      setLoading(true);
      setError("");
      try {
        const res = await api.getOverheadPasses(
          { lat: la, lon: lo, norad_id: nid, hours: 48, min_elevation: 10 },
          apiBase,
        );
        setData(res);
        setSelectedIdx(0);
      } catch (err) {
        setError(err.message || "Unable to compute overhead passes");
      } finally {
        setLoading(false);
      }
    },
    [apiBase],
  );

  useEffect(() => {
    loadPasses(lat, lon, noradId);
  }, [lat, lon, noradId, loadPasses]);

  const handleLocateMe = () => {
    if (!navigator.geolocation) {
      setError("Browser geolocation is not available.");
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setCityName("My Location");
        setLat(Number(pos.coords.latitude.toFixed(4)));
        setLon(Number(pos.coords.longitude.toFixed(4)));
      },
      () => setError("Location permission denied. Pick a preset city instead."),
    );
  };

  const passes = data?.passes || [];
  const selectedPass = passes[selectedIdx] || passes[0] || null;

  return (
    <section className="rounded-xl border border-white/8 bg-[#111114] p-4 sm:p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/8 pb-3">
        <div>
          <div className="flex items-center gap-2">
            <Eye className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-medium text-zinc-100">
              Overhead Pass Predictor · Spot Over Your City
            </h3>
          </div>
          <p className="mt-0.5 text-xs text-zinc-400">
            Real SGP4 topocentric Az/El passes + solar twilight &amp; Earth-shadow visibility physics (next 48h)
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={noradId}
            onChange={(e) => setNoradId(Number(e.target.value))}
            aria-label="Select satellite for pass prediction"
            className="h-8 rounded-md border border-white/10 bg-zinc-950 px-2.5 text-xs text-zinc-100 focus:border-sky-400/60 focus:outline-none"
          >
            {TARGET_SATS.map((s) => (
              <option key={s.norad} value={s.norad}>
                {s.label}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={handleLocateMe}
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-white/10 bg-zinc-900 px-2.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800"
          >
            <LocateFixed className="h-3.5 w-3.5 text-sky-400" />
            Use My Location
          </button>
        </div>
      </div>

      {/* City Preset Pills */}
      <div className="flex flex-wrap items-center gap-1.5">
        <MapPin className="mr-1 h-3.5 w-3.5 text-zinc-500" />
        {CITIES.map((c) => {
          const active = cityName === c.name;
          return (
            <button
              key={c.name}
              type="button"
              onClick={() => {
                setCityName(c.name);
                setLat(c.lat);
                setLon(c.lon);
              }}
              className={`rounded-md border px-2.5 py-1 text-xs transition ${
                active
                  ? "border-sky-400/40 bg-sky-500/12 text-sky-200"
                  : "border-white/8 bg-zinc-900 text-zinc-400 hover:border-white/15 hover:text-zinc-200"
              }`}
            >
              {c.name}
            </button>
          );
        })}
        <span className="ml-auto font-mono text-[11px] text-zinc-500 tabular-nums">
          {lat.toFixed(2)}°, {lon.toFixed(2)}°
        </span>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/25 bg-rose-500/10 p-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {loading ? (
        <div className="flex items-center justify-center gap-2 py-8 text-xs text-zinc-400">
          <Loader2 className="h-4 w-4 animate-spin" />
          Computing 48-hour SGP4 topocentric passes…
        </div>
      ) : passes.length > 0 ? (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="space-y-2 lg:col-span-8">
            {passes.slice(0, 6).map((p, idx) => {
              const isSel = idx === selectedIdx;
              const localTime = new Date(p.rise_utc).toLocaleString(undefined, {
                weekday: "short",
                hour: "2-digit",
                minute: "2-digit",
              });
              return (
                <button
                  key={p.rise_utc}
                  type="button"
                  onClick={() => setSelectedIdx(idx)}
                  className={`flex w-full flex-wrap items-center justify-between gap-2 rounded-lg border p-3 text-left transition ${
                    isSel
                      ? "border-sky-400/45 bg-zinc-900/90"
                      : "border-white/8 bg-zinc-950/70 hover:border-white/15"
                  }`}
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-zinc-100">{localTime}</span>
                      {p.is_visible ? (
                        <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-emerald-300">
                          VISIBLE NAKED EYE
                        </span>
                      ) : (
                        <span className="rounded border border-white/10 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                          {p.visibility}
                        </span>
                      )}
                    </div>
                    <div className="mt-1 font-mono text-[11px] text-zinc-400 tabular-nums">
                      {p.rise_compass} ({p.rise_azimuth_deg}°) → Peak {p.max_elevation_deg}° → {p.set_compass} ·{" "}
                      {Math.round(p.duration_s / 60)}m {p.duration_s % 60}s
                    </div>
                  </div>

                  <div className="text-right font-mono text-xs tabular-nums">
                    <div className="text-sky-300">{formatCountdown(p.starts_in_s)}</div>
                    <div className="text-[11px] text-zinc-500">{p.peak_slant_range_km} km range</div>
                  </div>
                </button>
              );
            })}
          </div>

          <div className="flex flex-col justify-between lg:col-span-4">
            <SkyDomePlot pass={selectedPass} />
            {data && (
              <div className="mt-2 flex items-center justify-between rounded-lg border border-white/8 bg-zinc-950/60 px-3 py-2 text-[11px] text-zinc-400 font-mono tabular-nums">
                <span>48h Passes: {data.total_passes}</span>
                <span className="text-emerald-300">Visible: {data.visible_passes}</span>
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="flex flex-col items-center justify-center py-6 text-center text-xs text-zinc-500">
          <Compass className="h-5 w-5 text-zinc-600" />
          <p className="mt-2">No passes ≥ 10° elevation found in the next 48 hours for this location.</p>
        </div>
      )}
    </section>
  );
}
