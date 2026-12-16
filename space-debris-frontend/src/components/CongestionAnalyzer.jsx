import React, { useCallback, useEffect, useState } from "react";
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  ZAxis,
  Tooltip,
  BarChart,
  Bar,
  CartesianGrid,
} from "recharts";
import { Flame, Layers, Loader2, RefreshCw } from "lucide-react";
import { api } from "../lib/api";
import { InfoTip } from "./InfoTip";

const GROUP_STYLES = {
  "cosmos-1408-debris": { label: "Cosmos 1408 ASAT", color: "#f43f5e" },
  "1999-025": { label: "Fengyun-1C ASAT", color: "#f59e0b" },
  "cosmos-2251-debris": { label: "Cosmos 2251", color: "#38bdf8" },
  "iridium-33-debris": { label: "Iridium 33", color: "#818cf8" },
  stations: { label: "Space Stations", color: "#10b981" },
};

export function CongestionAnalyzer({
  apiBase,
  liveDragScale = 1.0,
  plainMode = false,
}) {
  const [congestion, setCongestion] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Interactive Orbital Decay Lifetime Estimator
  const [altKm, setAltKm] = useState(420);
  const [ballistic, setBallistic] = useState(50);
  const [useLiveDrag, setUseLiveDrag] = useState(true);
  const [decay, setDecay] = useState(null);

  const loadCongestion = useCallback(
    async (force = false) => {
      setLoading(true);
      setError("");
      try {
        const res = await api.getLeoCongestion(force, apiBase);
        setCongestion(res);
      } catch (err) {
        setError(err.message || "Unable to load live LEO congestion catalog");
      } finally {
        setLoading(false);
      }
    },
    [apiBase],
  );

  useEffect(() => {
    loadCongestion(false);
  }, [loadCongestion]);

  useEffect(() => {
    let active = true;
    const scale = useLiveDrag ? Math.max(0.4, Number(liveDragScale) || 1.0) : 1.0;
    const timer = setTimeout(() => {
      api
        .getOrbitalDecay(
          { altitude_km: altKm, ballistic_coeff: ballistic, drag_density_scale: scale },
          apiBase,
        )
        .then((res) => {
          if (active) setDecay(res);
        })
        .catch(() => {});
    }, 120);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [altKm, ballistic, useLiveDrag, liveDragScale, apiBase]);

  const scatterByGroup = {};
  for (const pt of congestion?.scatter_points || []) {
    const g = pt.group || "other";
    if (!scatterByGroup[g]) scatterByGroup[g] = [];
    scatterByGroup[g].push(pt);
  }

  const shells = congestion?.altitude_shells || [];

  return (
    <section className="space-y-4 rounded-xl border border-white/8 bg-[#111114] p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/8 pb-3">
        <div>
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-sky-400" />
            <h3 className="text-sm font-medium text-zinc-100">
              NASA ODPO LEO Congestion &amp; Kessler Shell Analyzer
            </h3>
            <InfoTip
              title="LEO Debris Shells"
              text="Plots real tracked debris fragments by altitude and orbital tilt (inclination) so you can see where space junk clusters most densely — especially near 480 km (Cosmos-1408) and 800–850 km (Fengyun-1C / Cosmos-2251)."
            />
          </div>
          <p className="mt-0.5 text-xs text-zinc-400">
            Live Altitude vs. Inclination population across tracked CelesTrak debris clouds + re-entry decay calculator
          </p>
        </div>

        <div className="flex items-center gap-2">
          {congestion && (
            <span className="rounded-md border border-white/10 bg-zinc-900 px-2 py-1 font-mono text-[11px] text-zinc-300 tabular-nums">
              {congestion.total_leo_objects} LEO objects
            </span>
          )}
          <button
            type="button"
            onClick={() => loadCongestion(true)}
            disabled={loading}
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-white/10 bg-zinc-900 px-2.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {plainMode && (
        <div className="rounded-lg border border-sky-400/20 bg-sky-500/[0.05] px-3.5 py-2 text-xs text-zinc-200">
          <strong className="font-medium text-sky-300">In plain English:</strong>{" "}
          Space junk is not spread evenly — most debris sits in crowded highway bands around 480 km and 750–850 km altitude. Below 500 km, Earth’s thin air slowly pulls junk down to burn up; above 800 km, debris stays in orbit for centuries.
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-rose-500/25 bg-rose-500/10 p-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {loading && !congestion ? (
        <div className="flex items-center justify-center gap-2 py-10 text-xs text-zinc-400">
          <Loader2 className="h-4 w-4 animate-spin" />
          Analyzing live CelesTrak LEO debris clouds…
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
          {/* Altitude vs. Inclination Gabbard Scatter Plot */}
          <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-3.5 xl:col-span-7">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-medium text-zinc-200">
                Altitude (km) vs. Orbital Inclination (°)
              </span>
              <div className="flex flex-wrap items-center gap-2.5 text-[10px] text-zinc-400">
                {Object.entries(GROUP_STYLES).map(([k, st]) => (
                  <span key={k} className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full" style={{ backgroundColor: st.color }} />
                    {st.label}
                  </span>
                ))}
              </div>
            </div>

            <div className="h-[240px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 10, right: 12, bottom: 16, left: -14 }}>
                  <CartesianGrid stroke="rgba(255,255,255,0.05)" strokeDasharray="3 3" />
                  <XAxis
                    type="number"
                    dataKey="mean_alt_km"
                    name="Altitude"
                    unit=" km"
                    domain={[200, 1400]}
                    tick={{ fill: "#71717a", fontSize: 10 }}
                    axisLine={{ stroke: "rgba(255,255,255,0.08)" }}
                    tickLine={false}
                  />
                  <YAxis
                    type="number"
                    dataKey="inclination_deg"
                    name="Inclination"
                    unit="°"
                    domain={[0, 110]}
                    tick={{ fill: "#71717a", fontSize: 10 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <ZAxis range={[16, 16]} />
                  <Tooltip
                    cursor={{ strokeDasharray: "3 3", stroke: "rgba(255,255,255,0.2)" }}
                    contentStyle={{
                      backgroundColor: "#141418",
                      border: "1px solid rgba(255,255,255,0.12)",
                      borderRadius: "8px",
                      fontSize: "11px",
                      color: "#f4f4f5",
                    }}
                    formatter={(value, name) => [value, name]}
                  />
                  {Object.entries(scatterByGroup).map(([grp, pts]) => (
                    <Scatter
                      key={grp}
                      name={GROUP_STYLES[grp]?.label || grp}
                      data={pts}
                      fill={GROUP_STYLES[grp]?.color || "#a1a1aa"}
                      fillOpacity={0.78}
                    />
                  ))}
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* 50 km LEO Shell Density Histogram */}
          <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-3.5 xl:col-span-5">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-medium text-zinc-200">50 km Altitude Shell Density</span>
              {congestion?.peak_shell && (
                <span className="font-mono text-[11px] text-amber-300 tabular-nums">
                  Peak: {congestion.peak_shell.shell} km ({congestion.peak_shell.count})
                </span>
              )}
            </div>

            <div className="h-[240px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={shells} margin={{ top: 10, right: 8, bottom: 20, left: -20 }}>
                  <XAxis
                    dataKey="alt_min_km"
                    tick={{ fill: "#71717a", fontSize: 10 }}
                    axisLine={{ stroke: "rgba(255,255,255,0.08)" }}
                    tickLine={false}
                    interval={2}
                  />
                  <YAxis
                    tick={{ fill: "#71717a", fontSize: 10 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#141418",
                      border: "1px solid rgba(255,255,255,0.12)",
                      borderRadius: "8px",
                      fontSize: "11px",
                      color: "#f4f4f5",
                    }}
                    labelFormatter={(v) => `${v}–${Number(v) + 50} km shell`}
                  />
                  <Bar dataKey="count" fill="#38bdf8" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Interactive Physics-Based Orbital Decay Lifetime Calculator */}
      <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-white/8">
          <div className="flex items-center gap-2">
            <Flame className="h-4 w-4 text-amber-400" />
            <span className="text-xs font-semibold text-zinc-100">
              Orbital Decay &amp; Re-entry Lifetime Estimator
            </span>
            <InfoTip
              title="Orbital Decay Physics"
              text="Integrates circular-orbit atmospheric drag down to 120 km re-entry interface. Adjust altitude or toggle today's live NOAA solar drag scale to see how fast debris clears itself."
            />
          </div>

          <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-zinc-300">
            <input
              type="checkbox"
              checked={useLiveDrag}
              onChange={(e) => setUseLiveDrag(e.target.checked)}
              className="rounded border-white/20"
            />
            Apply Live NOAA Drag ({Number(liveDragScale || 1).toFixed(2)}×)
          </label>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-4 md:grid-cols-12 md:items-center">
          <div className="space-y-3 md:col-span-7">
            <div>
              <div className="flex items-center justify-between text-xs">
                <span className="text-zinc-400">Orbital Altitude</span>
                <span className="font-mono font-medium text-zinc-100 tabular-nums">{altKm} km</span>
              </div>
              <input
                type="range"
                min={200}
                max={900}
                step={10}
                value={altKm}
                onChange={(e) => setAltKm(Number(e.target.value))}
                aria-label="Orbital altitude in kilometers"
                className="mt-1.5 h-1.5 w-full cursor-pointer rounded-full bg-zinc-800"
              />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-zinc-600">
                <span>200 km</span>
                <span>420 km (ISS)</span>
                <span>550 km</span>
                <span>850 km (FY-1C)</span>
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <span className="text-zinc-400">Ballistic Coefficient (m / Cd·A)</span>
                <span className="font-mono font-medium text-zinc-100 tabular-nums">{ballistic} kg/m²</span>
              </div>
              <input
                type="range"
                min={10}
                max={200}
                step={5}
                value={ballistic}
                onChange={(e) => setBallistic(Number(e.target.value))}
                aria-label="Ballistic coefficient"
                className="mt-1.5 h-1.5 w-full cursor-pointer rounded-full bg-zinc-800"
              />
            </div>
          </div>

          <div className="rounded-lg border border-white/8 bg-[#111114] p-3.5 md:col-span-5">
            <div className="text-[10px] uppercase tracking-wider text-zinc-500">
              Estimated Natural Re-entry Lifetime
            </div>
            <div className="mt-1 font-mono text-lg font-semibold text-zinc-50 tabular-nums">
              {decay?.lifetime_label || "Calculating…"}
            </div>
            {decay && (
              <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-white/6 pt-2 font-mono text-[11px] text-zinc-400 tabular-nums">
                <span>Decay: {decay.initial_decay_m_per_day} m/day</span>
                <span>Drag: {decay.drag_density_scale}×</span>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
