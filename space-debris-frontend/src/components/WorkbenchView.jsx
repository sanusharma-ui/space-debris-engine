import React, { useEffect, useState } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  CartesianGrid,
  Legend,
  XAxis,
  YAxis,
  Tooltip,
} from "recharts";
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Compass,
  Dice5,
  Loader2,
  Send,
  TrendingUp,
} from "lucide-react";

import { api, formatDistance, formatProbability } from "../lib/api";
import { BPlaneBullseye } from "./BPlaneBullseye";

const TABS = [
  { id: "avoidance", label: "Avoidance Optimizer", icon: Compass },
  { id: "tradespace", label: "Burn Trade-Space", icon: TrendingUp },
  { id: "montecarlo", label: "Monte Carlo Lab", icon: Dice5 },
  { id: "assistant", label: "Mission AI", icon: Bot },
];

export function WorkbenchView({
  apiBase,
  prefill,
  scanData,
  spaceOverview,
}) {
  const [activeTab, setActiveTab] = useState("avoidance");
  const [sourceMode, setSourceMode] = useState(prefill?.debrisNoradId ? "live-norad" : "preset");

  // Shared scenario inputs
  const [satNorad, setSatNorad] = useState(prefill?.targetNoradId || 25544);
  const [debNorad, setDebNorad] = useState(prefill?.debrisNoradId || 49863);
  const [lookahead, setLookahead] = useState(900);

  // Avoidance controls
  const [deltaV, setDeltaV] = useState(0.5);
  const [burnTime, setBurnTime] = useState(0);
  const [avLoading, setAvLoading] = useState(false);
  const [avError, setAvError] = useState("");
  const [avResult, setAvResult] = useState(null);

  // Trade-Space controls
  const [tsPoints, setTsPoints] = useState(6);
  const [tsLoading, setTsLoading] = useState(false);
  const [tsError, setTsError] = useState("");
  const [tsResult, setTsResult] = useState(null);

  // Monte Carlo controls
  const [mcSamples, setMcSamples] = useState(80);
  const [mcSeed, setMcSeed] = useState(42);
  const [mcLoading, setMcLoading] = useState(false);
  const [mcError, setMcError] = useState("");
  const [mcResult, setMcResult] = useState(null);

  // Mission AI Assistant
  const [aiPrompt, setAiPrompt] = useState("");
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState("");
  const [aiMessages, setAiMessages] = useState([]);

  useEffect(() => {
    if (prefill?.targetNoradId && prefill?.debrisNoradId) {
      setSatNorad(prefill.targetNoradId);
      setDebNorad(prefill.debrisNoradId);
      setSourceMode("live-norad");
    }
  }, [prefill]);

  const buildBasePayload = async () => {
    if (sourceMode === "live-norad") {
      return {
        satellite_norad_id: Number(satNorad),
        debris_norad_id: Number(debNorad),
      };
    }
    const preset = await api.getManualPreset(apiBase);
    return {
      sat_pos: preset.sat_pos,
      sat_vel: preset.sat_vel,
      debris_states: preset.debris_states,
    };
  };

  const handleRunAvoidance = async () => {
    setAvLoading(true);
    setAvError("");
    try {
      const base = await buildBasePayload();
      const res = await api.runAvoidance(
        {
          ...base,
          lookahead: Number(lookahead),
          delta_v_ms: Number(deltaV),
          burn_time_s: Number(burnTime),
        },
        apiBase,
      );
      setAvResult(res);
    } catch (err) {
      setAvError(err.message || "Avoidance optimization failed");
    } finally {
      setAvLoading(false);
    }
  };

  const handleRunTradeSpace = async () => {
    setTsLoading(true);
    setTsError("");
    try {
      const base = await buildBasePayload();
      const res = await api.runTradeSpace(
        {
          ...base,
          lookahead: Number(lookahead),
          delta_v_ms: Number(deltaV),
          n_points: Number(tsPoints),
        },
        apiBase,
      );
      setTsResult(res);
    } catch (err) {
      setTsError(err.message || "Trade-space sweep failed");
    } finally {
      setTsLoading(false);
    }
  };

  const handleRunMonteCarlo = async () => {
    setMcLoading(true);
    setMcError("");
    try {
      const base = await buildBasePayload();
      const res = await api.runMonteCarlo(
        {
          ...base,
          lookahead: Math.min(Number(lookahead), 1800),
          dt: 2.0,
          num_simulations: Number(mcSamples),
          seed: Number(mcSeed),
        },
        apiBase,
      );
      setMcResult(res);
    } catch (err) {
      setMcError(err.message || "Monte Carlo simulation failed");
    } finally {
      setMcLoading(false);
    }
  };

  const handleAskAi = async (e) => {
    e.preventDefault();
    const q = aiPrompt.trim();
    if (!q || aiLoading) return;

    setAiPrompt("");
    setAiError("");
    setAiMessages((prev) => [...prev, { role: "user", text: q }]);
    setAiLoading(true);

    const context = {
      live_scan_summary: scanData?.summary || null,
      target: scanData?.target
        ? {
            name: scanData.target.name,
            norad_id: scanData.target.norad_id,
            altitude_km: scanData.target.orbital_elements?.altitude_km,
          }
        : null,
      top_conjunction: scanData?.top_conjunctions?.[0] || null,
      avoidance_recommendation: avResult?.recommended || scanData?.avoidance?.recommended || null,
      space_weather: spaceOverview?.weather
        ? {
            kp: spaceOverview.weather.kp_index,
            scale: spaceOverview.weather.geomagnetic_scale,
            f107: spaceOverview.weather.solar_flux_f107_sfu,
            drag_scale: spaceOverview.weather.leo_drag_model?.drag_density_scale,
          }
        : null,
    };

    try {
      const res = await api.askAi(q, context, apiBase);
      setAiMessages((prev) => [
        ...prev,
        { role: "assistant", text: res.message, provider: res.provider },
      ]);
    } catch (err) {
      setAiError(err.message || "Mission AI unavailable");
    } finally {
      setAiLoading(false);
    }
  };

  const mcHistogramData = (mcResult?.histogram || []).map((b) => ({
    range: `${Math.round(b.min_m)}–${Math.round(b.max_m)}m`,
    count: b.count,
  }));

  return (
    <div className="space-y-5">
      <div>
        <p className="text-xs font-medium text-zinc-400">
          Interactive Physics Lab · Engine-2 RK45 · Covariance Monte Carlo · Mission AI
        </p>
        <h2 className="mt-1 text-xl font-semibold tracking-tight text-zinc-50 sm:text-2xl">
          Analysis Workbench
        </h2>
      </div>

      {/* Accessible single-row tablist (modern-web-guidance: tabs) */}
      <div>
        <div
          role="tablist"
          aria-label="Workbench analysis tools"
          className="sl-tablist"
        >
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const selected = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                id={`wb-tab-${tab.id}`}
                aria-selected={selected}
                onClick={(e) => {
                  setActiveTab(tab.id);
                  e.currentTarget.scrollIntoView({ block: "nearest", inline: "nearest" });
                }}
                className="sl-tab inline-flex items-center gap-2"
              >
                <Icon className="h-3.5 w-3.5" />
                {tab.label}
              </button>
            );
          })}
        </div>

        {/* Shared Scenario Selector (for Avoidance & Monte Carlo tabs) */}
        {activeTab !== "assistant" && (
          <div className="mt-4 rounded-xl border border-white/8 bg-[#111114] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-white/8">
              <span className="text-xs font-medium text-zinc-300">Conjunction Pair Source</span>
              <div className="inline-flex rounded-lg border border-white/10 bg-zinc-950 p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setSourceMode("preset")}
                  className={`rounded-md px-2.5 py-1 font-medium transition ${
                    sourceMode === "preset"
                      ? "bg-zinc-800 text-zinc-50"
                      : "text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  LEO Close-Approach Preset
                </button>
                <button
                  type="button"
                  onClick={() => setSourceMode("live-norad")}
                  className={`rounded-md px-2.5 py-1 font-medium transition ${
                    sourceMode === "live-norad"
                      ? "bg-zinc-800 text-zinc-50"
                      : "text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  Live NORAD Pair
                </button>
              </div>
            </div>

            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
              {sourceMode === "live-norad" && (
                <>
                  <label className="flex flex-col gap-1">
                    <span className="text-[11px] uppercase tracking-wider text-zinc-500">
                      Target NORAD ID
                    </span>
                    <input
                      type="number"
                      value={satNorad}
                      onChange={(e) => setSatNorad(e.target.value)}
                      className="h-9 rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 focus:border-sky-400/60 focus:outline-none"
                    />
                  </label>
                  <label className="flex flex-col gap-1">
                    <span className="text-[11px] uppercase tracking-wider text-zinc-500">
                      Debris NORAD ID {prefill?.debrisName ? `(${prefill.debrisName})` : ""}
                    </span>
                    <input
                      type="number"
                      value={debNorad}
                      onChange={(e) => setDebNorad(e.target.value)}
                      className="h-9 rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 focus:border-sky-400/60 focus:outline-none"
                    />
                  </label>
                </>
              )}
              <label className="flex flex-col gap-1">
                <span className="text-[11px] uppercase tracking-wider text-zinc-500">
                  Horizon (seconds)
                </span>
                <input
                  type="number"
                  min={30}
                  max={7200}
                  value={lookahead}
                  onChange={(e) => setLookahead(e.target.value)}
                  className="h-9 rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 focus:border-sky-400/60 focus:outline-none"
                />
              </label>
            </div>
          </div>
        )}

        {/* TAB 1: AVOIDANCE OPTIMIZER */}
        <div
          role="tabpanel"
          aria-labelledby="wb-tab-avoidance"
          hidden={activeTab !== "avoidance"}
        >
          <div className="mt-4 space-y-4">
            <div className="rounded-xl border border-white/8 bg-[#111114] p-4">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 sm:items-end">
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] uppercase tracking-wider text-zinc-500">
                    Maneuver Δv Budget (m/s)
                  </span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.05"
                    max="25"
                    value={deltaV}
                    onChange={(e) => setDeltaV(e.target.value)}
                    className="h-9 rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 focus:border-sky-400/60 focus:outline-none"
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <span className="text-[11px] uppercase tracking-wider text-zinc-500">
                    Burn Lead Time (T+ sec)
                  </span>
                  <input
                    type="number"
                    min="0"
                    max={Math.max(0, Number(lookahead) - 10)}
                    value={burnTime}
                    onChange={(e) => setBurnTime(e.target.value)}
                    className="h-9 rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 focus:border-sky-400/60 focus:outline-none"
                  />
                </label>

                <button
                  type="button"
                  onClick={handleRunAvoidance}
                  disabled={avLoading}
                  className="inline-flex h-9 items-center justify-center gap-2 rounded-lg bg-zinc-50 px-4 text-xs font-medium text-zinc-950 transition hover:bg-zinc-200 disabled:opacity-60"
                >
                  {avLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Compass className="h-3.5 w-3.5" />}
                  Optimize &amp; Verify Burn
                </button>
              </div>
            </div>

            {avError && (
              <div className="rounded-xl border border-rose-500/25 bg-rose-500/10 p-3.5 text-xs text-rose-200">
                {avError}
              </div>
            )}

            {avResult?.verified && (
              <div className="space-y-4 rounded-xl border border-white/8 bg-[#111114] p-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="inline-flex items-center gap-1.5 text-xs text-emerald-400">
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      Engine-2 RK45 Verified Optimal Maneuver
                    </div>
                    <h3 className="mt-1 font-mono text-lg font-semibold text-zinc-50">
                      {avResult.recommended.label} · {avResult.delta_v_ms.toFixed(2)} m/s
                    </h3>
                  </div>
                  <div className="text-right font-mono text-xs tabular-nums">
                    <div className="text-emerald-300">
                      +{formatDistance(avResult.recommended.miss_gain_m)} miss gain
                    </div>
                    <div className="text-zinc-500">
                      Perigee {avResult.recommended.post_perigee_km?.toFixed(1)} km
                    </div>
                  </div>
                </div>

                <p className="text-xs leading-relaxed text-zinc-400">{avResult.rationale}</p>

                {avResult.nominal?.b_plane && (
                  <BPlaneBullseye
                    nominalBPlane={avResult.nominal.b_plane}
                    candidates={avResult.candidates || []}
                    recommendedAxis={avResult.recommended.axis}
                    nominalMissM={avResult.nominal.miss_distance_m}
                    debrisName={avResult.target_debris_id || "Debris"}
                  />
                )}

                <div
                  tabIndex={0}
                  role="region"
                  aria-label="RK45 candidate burn comparison"
                  className="sl-table-wrap sl-scroller"
                >
                  <table className="sl-table">
                    <thead>
                      <tr>
                        <th>Axis</th>
                        <th>Post-Burn Miss</th>
                        <th>Miss Gain</th>
                        <th>Post Pc</th>
                        <th>Post Perigee</th>
                        <th>Safety</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(avResult.candidates || []).map((c) => (
                        <tr
                          key={c.axis}
                          data-selected={c.axis === avResult.recommended.axis ? "true" : "false"}
                        >
                          <th scope="row" className="font-mono">
                            {c.label}
                          </th>
                          <td data-label="Post-Burn Miss" className="font-mono text-zinc-100 tabular-nums">
                            {formatDistance(c.miss_distance_m)}
                          </td>
                          <td
                            data-label="Miss Gain"
                            className={`font-mono tabular-nums ${
                              c.miss_gain_m >= 0 ? "text-emerald-400" : "text-rose-400"
                            }`}
                          >
                            {c.miss_gain_m >= 0 ? "+" : ""}
                            {formatDistance(c.miss_gain_m)}
                          </td>
                          <td data-label="Post Pc" className="font-mono text-zinc-300 tabular-nums">
                            {formatProbability(c.collision_probability)}
                          </td>
                          <td data-label="Post Perigee" className="font-mono text-zinc-300 tabular-nums">
                            {c.post_perigee_km?.toFixed(1)} km
                          </td>
                          <td data-label="Safety">
                            {c.perigee_safe ? (
                              <span className="text-xs text-emerald-400">Safe</span>
                            ) : (
                              <span className="text-xs text-amber-400">Low Perigee</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* TAB 2: NASA CARA BURN TRADE-SPACE */}
        <div
          role="tabpanel"
          aria-labelledby="wb-tab-tradespace"
          hidden={activeTab !== "tradespace"}
        >
          <div className="mt-4 space-y-4">
            <div className="rounded-xl border border-white/8 bg-[#111114] p-4">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 sm:items-end">
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] uppercase tracking-wider text-zinc-500">
                    Fixed Δv Budget (m/s)
                  </span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.05"
                    max="25"
                    value={deltaV}
                    onChange={(e) => setDeltaV(e.target.value)}
                    className="h-9 rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 focus:border-sky-400/60 focus:outline-none"
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <span className="text-[11px] uppercase tracking-wider text-zinc-500">
                    Sweep Samples
                  </span>
                  <input
                    type="number"
                    min="3"
                    max="10"
                    value={tsPoints}
                    onChange={(e) => setTsPoints(e.target.value)}
                    className="h-9 rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 focus:border-sky-400/60 focus:outline-none"
                  />
                </label>

                <button
                  type="button"
                  onClick={handleRunTradeSpace}
                  disabled={tsLoading}
                  className="inline-flex h-9 items-center justify-center gap-2 rounded-lg bg-zinc-50 px-4 text-xs font-medium text-zinc-950 transition hover:bg-zinc-200 disabled:opacity-60"
                >
                  {tsLoading ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <TrendingUp className="h-3.5 w-3.5" />
                  )}
                  Run Lead-Time Sweep
                </button>
              </div>
            </div>

            {tsError && (
              <div className="rounded-xl border border-rose-500/25 bg-rose-500/10 p-3.5 text-xs text-rose-200">
                {tsError}
              </div>
            )}

            {tsResult && (
              <div className="space-y-4 rounded-xl border border-white/8 bg-[#111114] p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-emerald-400">
                      NASA CARA Lead-Time Trade-Space · Δv = {tsResult.delta_v_ms} m/s
                    </div>
                    <p className="mt-0.5 text-xs text-zinc-400">
                      Nominal miss {formatDistance(tsResult.nominal_miss_m)} at T+{tsResult.nominal_tca_s}s → Optimal{" "}
                      <strong className="font-mono text-zinc-100">
                        {tsResult.optimal_point?.best_axis}
                      </strong>{" "}
                      burn {tsResult.optimal_point?.lead_time_before_tca_s}s before TCA yields{" "}
                      <strong className="font-mono text-emerald-300">
                        {formatDistance(tsResult.optimal_point?.best_miss_m)}
                      </strong>
                    </p>
                  </div>
                </div>

                <div className="h-[260px] w-full rounded-lg border border-white/8 bg-zinc-950/75 p-3">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={tsResult.points || []} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                      <CartesianGrid stroke="rgba(255,255,255,0.05)" strokeDasharray="3 3" />
                      <XAxis
                        dataKey="lead_time_before_tca_s"
                        tick={{ fill: "#71717a", fontSize: 10 }}
                        tickFormatter={(v) => `${Math.round(v)}s`}
                        axisLine={{ stroke: "rgba(255,255,255,0.08)" }}
                        tickLine={false}
                      />
                      <YAxis
                        tick={{ fill: "#71717a", fontSize: 10 }}
                        tickFormatter={(v) => `${Math.round(v)}m`}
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
                        labelFormatter={(v) => `Burn ${v}s before TCA`}
                        formatter={(v) => formatDistance(v)}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Line type="monotone" dataKey="prograde_miss_m" name="Prograde (+T)" stroke="#38bdf8" strokeWidth={2} dot={{ r: 3 }} />
                      <Line type="monotone" dataKey="retrograde_miss_m" name="Retrograde (-T)" stroke="#10b981" strokeWidth={2} dot={{ r: 3 }} />
                      <Line type="monotone" dataKey="radial_miss_m" name="Radial (+R)" stroke="#f59e0b" strokeWidth={1.8} dot={{ r: 3 }} />
                      <Line type="monotone" dataKey="normal_miss_m" name="Normal (+N)" stroke="#a1a1aa" strokeWidth={1.6} dot={{ r: 3 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* TAB 3: MONTE CARLO LAB */}
        <div
          role="tabpanel"
          aria-labelledby="wb-tab-montecarlo"
          hidden={activeTab !== "montecarlo"}
        >
          <div className="mt-4 space-y-4">
            <div className="rounded-xl border border-white/8 bg-[#111114] p-4">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 sm:items-end">
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] uppercase tracking-wider text-zinc-500">
                    Samples (N)
                  </span>
                  <input
                    type="number"
                    min="10"
                    max="500"
                    value={mcSamples}
                    onChange={(e) => setMcSamples(e.target.value)}
                    className="h-9 rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 focus:border-sky-400/60 focus:outline-none"
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <span className="text-[11px] uppercase tracking-wider text-zinc-500">
                    Random Seed
                  </span>
                  <input
                    type="number"
                    value={mcSeed}
                    onChange={(e) => setMcSeed(e.target.value)}
                    className="h-9 rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 focus:border-sky-400/60 focus:outline-none"
                  />
                </label>

                <button
                  type="button"
                  onClick={handleRunMonteCarlo}
                  disabled={mcLoading}
                  className="inline-flex h-9 items-center justify-center gap-2 rounded-lg bg-zinc-50 px-4 text-xs font-medium text-zinc-950 transition hover:bg-zinc-200 disabled:opacity-60"
                >
                  {mcLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Dice5 className="h-3.5 w-3.5" />}
                  Run Monte Carlo
                </button>
              </div>
            </div>

            {mcError && (
              <div className="rounded-xl border border-rose-500/25 bg-rose-500/10 p-3.5 text-xs text-rose-200">
                {mcError}
              </div>
            )}

            {mcResult && (
              <div className="space-y-4 rounded-xl border border-white/8 bg-[#111114] p-5">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 font-mono tabular-nums">
                  <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-3">
                    <div className="text-[10px] uppercase text-zinc-500">MC Collision Prob.</div>
                    <div className="mt-1 text-lg font-semibold text-zinc-50">
                      {formatProbability(mcResult.collision_probability)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-3">
                    <div className="text-[10px] uppercase text-zinc-500">Conjunction Prob.</div>
                    <div className="mt-1 text-lg font-semibold text-sky-300">
                      {formatProbability(mcResult.conjunction_probability)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-3">
                    <div className="text-[10px] uppercase text-zinc-500">Median Miss (p50)</div>
                    <div className="mt-1 text-lg font-semibold text-zinc-100">
                      {formatDistance(mcResult.miss_distance_percentiles?.p50)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-3">
                    <div className="text-[10px] uppercase text-zinc-500">Worst 1% (p01)</div>
                    <div className="mt-1 text-lg font-semibold text-amber-300">
                      {formatDistance(mcResult.miss_distance_percentiles?.p01)}
                    </div>
                  </div>
                </div>

                {mcHistogramData.length > 0 && (
                  <div className="rounded-lg border border-white/8 bg-zinc-950/70 p-4">
                    <div className="mb-2 flex items-center justify-between text-xs">
                      <span className="font-medium text-zinc-300">
                        Miss Distance Distribution ({mcResult.num_simulations} Cholesky RK45 Draws)
                      </span>
                      <span className="font-mono text-[11px] text-zinc-500">
                        Mean {formatDistance(mcResult.average_miss_distance)} ± {formatDistance(mcResult.std_miss_distance)}
                      </span>
                    </div>
                    <div className="h-[220px] w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={mcHistogramData} margin={{ top: 8, right: 8, left: -20, bottom: 16 }}>
                          <XAxis
                            dataKey="range"
                            tick={{ fill: "#71717a", fontSize: 10 }}
                            axisLine={{ stroke: "rgba(255,255,255,0.08)" }}
                            tickLine={false}
                            angle={-20}
                            textAnchor="end"
                          />
                          <YAxis
                            tick={{ fill: "#71717a", fontSize: 10 }}
                            axisLine={false}
                            tickLine={false}
                          />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#141418",
                              border: "1px solid rgba(255,255,255,0.1)",
                              borderRadius: "8px",
                              fontSize: "12px",
                              color: "#f4f4f5",
                            }}
                          />
                          <Bar dataKey="count" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* TAB 3: MISSION AI ASSISTANT */}
        <div
          role="tabpanel"
          aria-labelledby="wb-tab-assistant"
          hidden={activeTab !== "assistant"}
        >
          <div className="mt-4 flex flex-col rounded-xl border border-white/8 bg-[#111114] overflow-hidden">
            <div className="border-b border-white/8 px-4 py-3">
              <h3 className="text-sm font-medium text-zinc-100">Context-Aware Mission AI</h3>
              <p className="text-xs text-zinc-400">
                Automatically receives your latest Live Scan, RK45 avoidance burn, and NOAA space weather telemetry.
              </p>
            </div>

            <div className="sl-scroller min-h-[260px] max-h-[420px] space-y-3 overflow-y-auto p-4">
              {aiMessages.length === 0 ? (
                <div className="space-y-3 py-6 text-center">
                  <p className="text-xs text-zinc-400">Try asking about the current orbital picture:</p>
                  <div className="flex flex-wrap justify-center gap-2">
                    {[
                      "Summarize the top conjunction risk and recommended burn.",
                      "How does today's Kp-index affect LEO atmospheric drag?",
                      "Explain why prograde burns are fuel-efficient in LEO.",
                    ].map((promptText) => (
                      <button
                        key={promptText}
                        type="button"
                        onClick={() => setAiPrompt(promptText)}
                        className="rounded-lg border border-white/10 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300 transition hover:bg-zinc-800 hover:text-white"
                      >
                        {promptText}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                aiMessages.map((m, idx) => (
                  <div
                    key={idx}
                    className={`rounded-lg border p-3 text-xs leading-relaxed ${
                      m.role === "user"
                        ? "ml-auto max-w-[85%] border-white/10 bg-zinc-900 text-zinc-100"
                        : "mr-auto max-w-[92%] border-sky-400/20 bg-sky-500/[0.05] text-zinc-200 whitespace-pre-wrap"
                    }`}
                  >
                    {m.text}
                  </div>
                ))
              )}

              {aiError && (
                <div className="flex items-center gap-2 rounded-lg border border-amber-500/25 bg-amber-500/10 p-3 text-xs text-amber-200">
                  <AlertTriangle className="h-4 w-4 shrink-0" />
                  <span>{aiError}</span>
                </div>
              )}
            </div>

            <form
              onSubmit={handleAskAi}
              className="flex items-center gap-2 border-t border-white/8 bg-zinc-950/80 p-3"
            >
              <input
                type="text"
                value={aiPrompt}
                onChange={(e) => setAiPrompt(e.target.value)}
                placeholder="Ask about conjunction geometry, avoidance Δv, or space weather…"
                className="h-9 flex-1 rounded-lg border border-white/10 bg-zinc-900 px-3 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-sky-400/60 focus:outline-none"
              />
              <button
                type="submit"
                disabled={aiLoading || !aiPrompt.trim()}
                className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-zinc-50 px-3.5 text-xs font-medium text-zinc-950 transition hover:bg-zinc-200 disabled:opacity-50"
              >
                {aiLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
                Send
              </button>
            </form>
          </div>
        </div>
      </div>
    </div>
  );
}
