import React, { useState } from "react";
import { motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Compass,
  Download,
  Loader2,
  Radar,
  RefreshCw,
  Satellite,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";

import { OrbitCanvas3D } from "./OrbitCanvas3D";
import { BPlaneBullseye } from "./BPlaneBullseye";
import { InfoTip } from "./InfoTip";
import {
  api,
  formatDistance,
  formatDuration,
  formatProbability,
  formatSpeed,
  formatUtcShort,
  threatBadgeClasses,
} from "../lib/api";

const HORIZON_OPTIONS = [
  { label: "90m (1 Orbit)", value: 5400 },
  { label: "3 Hours", value: 10800 },
  { label: "6 Hours", value: 21600 },
  { label: "12 Hours", value: 43200 },
];

const DEFAULT_FEATURED = [
  { norad_id: 25544, name: "ISS (ZARYA)", nominal_alt_km: 420 },
  { norad_id: 48274, name: "CSS (TIANGONG)", nominal_alt_km: 390 },
  { norad_id: 20580, name: "HUBBLE (HST)", nominal_alt_km: 525 },
  { norad_id: 43013, name: "NOAA 20", nominal_alt_km: 830 },
  { norad_id: 39084, name: "LANDSAT 8", nominal_alt_km: 705 },
];

const DEFAULT_GROUPS = [
  "cosmos-1408-debris",
  "cosmos-2251-debris",
  "iridium-33-debris",
  "1999-025",
  "stations",
];

const cardVariants = {
  hidden: { opacity: 0, y: 10 },
  show: (i) => ({
    opacity: 1,
    y: 0,
    transition: { duration: 0.28, delay: i * 0.04, ease: [0.22, 1, 0.36, 1] },
  }),
};

export function LiveScanView({
  scanData,
  loading,
  error,
  catalogMeta,
  apiBase,
  plainMode = false,
  onRunScan,
  onInspectInWorkbench,
}) {
  const [targetNorad, setTargetNorad] = useState(25544);
  const [customNorad, setCustomNorad] = useState("");
  const [lookahead, setLookahead] = useState(5400);
  const [selectedGroups, setSelectedGroups] = useState(DEFAULT_GROUPS);
  const [showFilters, setShowFilters] = useState(false);
  const [selectedDebrisId, setSelectedDebrisId] = useState(null);
  const [showAllCandidates, setShowAllCandidates] = useState(false);
  const [cdmExported, setCdmExported] = useState(false);

  const featuredTargets = catalogMeta?.featured_targets || DEFAULT_FEATURED;
  const groupCatalog = catalogMeta?.groups || {};

  const toggleGroup = (key) => {
    setSelectedGroups((prev) =>
      prev.includes(key)
        ? prev.length > 1
          ? prev.filter((g) => g !== key)
          : prev
        : [...prev, key],
    );
  };

  const triggerScan = () => {
    const chosenId = customNorad.trim() ? Number(customNorad.trim()) : Number(targetNorad);
    if (!Number.isFinite(chosenId) || chosenId <= 0) return;
    onRunScan({
      target_norad_id: chosenId,
      groups: selectedGroups,
      force_refresh: true,
      lookahead: Number(lookahead),
      max_debris: 120,
      max_confirmations: 5,
      compute_avoidance: true,
      avoidance_delta_v_ms: 0.5,
    });
  };

  const summary = scanData?.summary;
  const target = scanData?.target;
  const liveMeta = scanData?.live_meta;
  const confirmations = scanData?.confirmations || [];
  const conjunctions = scanData?.top_conjunctions || [];
  const avoidance = scanData?.avoidance;
  const weather = scanData?.space_weather;
  const dragScale = scanData?.meta?.drag_density_scale;

  const closest = conjunctions[0] || null;
  const topConfirmation = confirmations[0] || null;
  const threat = summary?.threat_level || "NOMINAL";

  const handleExportCdm = async () => {
    const primary = topConfirmation || closest;
    if (!primary) return;
    try {
      const res = await api.exportCdm(
        {
          object1_name: target?.name || "SATELLITE",
          object1_norad: target?.norad_id || null,
          object2_name: primary.debris_id || "DEBRIS",
          object2_norad: primary.norad_id || null,
          tca_utc: closest?.tca_utc || scanData?.meta?.timestamp_utc || new Date().toISOString(),
          miss_distance_m: Number(primary.miss_distance ?? 0),
          relative_speed_ms: primary.relative_velocity ?? null,
          miss_rtn_m: primary.miss_rtn_m || null,
          collision_probability: primary.collision_probability ?? primary.probability ?? null,
          avoidance: avoidance?.verified ? avoidance : null,
        },
        apiBase,
      );
      const blob = new Blob([res.kvn], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = res.filename || "conjunction_cdm.txt";
      a.click();
      URL.revokeObjectURL(url);
      navigator.clipboard?.writeText?.(res.kvn).catch(() => {});
      setCdmExported(true);
      setTimeout(() => setCdmExported(false), 2500);
    } catch {
      // ignore export error
    }
  };

  return (
    <div className="space-y-5">
      {/* Hero One-Click Live Scan Bar */}
      <section className="rounded-xl border border-white/8 bg-[#111114] p-4 sm:p-5">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-2 text-xs font-medium text-zinc-400">
              <span className="relative flex h-2 w-2">
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-50" />
                <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-400" />
              </span>
              Automated Live CelesTrak GP · Hoots Shell Filter · Engine-1 + Engine-2 RK45
            </div>
            <h2 className="text-xl font-semibold tracking-tight text-zinc-50 sm:text-2xl">
              Live Conjunction Scan
            </h2>
            <p className="max-w-2xl text-sm text-zinc-400">
              Pulls fresh orbital elements directly from live space catalogs, filters to the target’s altitude shell,
              screens via vectorized SGP4, and verifies closest approaches with adaptive RK45 + RTN avoidance optimization.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => setShowFilters((s) => !s)}
              className="inline-flex h-10 items-center gap-2 rounded-lg border border-white/10 bg-zinc-900 px-3.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800"
            >
              <SlidersHorizontal className="h-3.5 w-3.5 text-zinc-400" />
              Parameters
              {showFilters ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>

            <button
              type="button"
              onClick={triggerScan}
              disabled={loading}
              className="inline-flex h-10 items-center gap-2 rounded-lg bg-zinc-50 px-4 text-sm font-medium text-zinc-950 transition hover:bg-zinc-200 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Scanning Live Space…
                </>
              ) : (
                <>
                  <Radar className="h-4 w-4" />
                  Run Live Scan
                </>
              )}
            </button>
          </div>
        </div>

        {/* Target & Horizon Quick Row */}
        <div className="mt-4 grid grid-cols-1 gap-3 border-t border-white/8 pt-4 sm:grid-cols-2 lg:grid-cols-4">
          <label className="flex flex-col gap-1.5">
            <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
              Target Spacecraft
            </span>
            <select
              value={targetNorad}
              onChange={(e) => {
                setTargetNorad(Number(e.target.value));
                setCustomNorad("");
              }}
              className="h-9 rounded-lg border border-white/10 bg-zinc-950 px-2.5 text-xs text-zinc-100 focus:border-sky-400/60 focus:outline-none"
            >
              {featuredTargets.map((t) => (
                <option key={t.norad_id} value={t.norad_id}>
                  {t.name} · #{t.norad_id} ({t.nominal_alt_km} km)
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
              Custom NORAD ID (Optional)
            </span>
            <input
              type="number"
              inputMode="numeric"
              placeholder="e.g. 25544"
              value={customNorad}
              onChange={(e) => setCustomNorad(e.target.value)}
              className="h-9 rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-sky-400/60 focus:outline-none"
            />
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
              Prediction Horizon
            </span>
            <select
              value={lookahead}
              onChange={(e) => setLookahead(Number(e.target.value))}
              className="h-9 rounded-lg border border-white/10 bg-zinc-950 px-2.5 text-xs text-zinc-100 focus:border-sky-400/60 focus:outline-none"
            >
              {HORIZON_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>

          <div className="flex flex-col justify-end">
            <div className="flex h-9 items-center justify-between rounded-lg border border-white/8 bg-zinc-950/70 px-3 text-xs">
              <span className="text-zinc-500">Active Debris Clouds</span>
              <span className="font-mono font-medium text-zinc-200 tabular-nums">
                {selectedGroups.length} groups
              </span>
            </div>
          </div>
        </div>

        {/* Expandable Debris Cloud Selector */}
        {showFilters && (
          <div className="mt-3 rounded-lg border border-white/8 bg-zinc-950/70 p-3">
            <p className="mb-2 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
              CelesTrak GP Catalog Groups (Auto-Fetched Fresh)
            </p>
            <div className="flex flex-wrap gap-2">
              {Object.entries(
                Object.keys(groupCatalog).length
                  ? groupCatalog
                  : Object.fromEntries(DEFAULT_GROUPS.map((g) => [g, { label: g }])),
              ).map(([key, info]) => {
                const active = selectedGroups.includes(key);
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => toggleGroup(key)}
                    className={`rounded-md border px-2.5 py-1 text-xs font-medium transition ${
                      active
                        ? "border-sky-400/40 bg-sky-500/12 text-sky-200"
                        : "border-white/8 bg-zinc-900 text-zinc-400 hover:border-white/15 hover:text-zinc-200"
                    }`}
                  >
                    {info.label || key}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Provenance Strip after scan */}
        {liveMeta && (
          <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-white/8 pt-3 text-xs text-zinc-400">
            <span className="inline-flex items-center gap-1.5">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  liveMeta.freshness === "live_network"
                    ? "bg-emerald-400"
                    : liveMeta.freshness === "live_cache"
                      ? "bg-sky-400"
                      : "bg-amber-400"
                }`}
              />
              Source:{" "}
              <strong className="font-medium text-zinc-200">
                {liveMeta.freshness === "live_network"
                  ? "Fresh Live CelesTrak"
                  : liveMeta.freshness === "live_cache"
                    ? "Live Cache"
                    : "Stale Cache Fallback"}
              </strong>
            </span>
            <span className="tabular-nums">
              Catalog: <strong className="font-mono text-zinc-200">{liveMeta.filter?.total_unique_catalog_objects ?? "—"}</strong>{" "}
              → Shell Matched: <strong className="font-mono text-zinc-200">{liveMeta.filter?.shell_matched_objects ?? "—"}</strong>{" "}
              → Screened: <strong className="font-mono text-zinc-200">{summary?.screened_objects ?? conjunctions.length}</strong>
            </span>
            {dragScale !== undefined && (
              <span className="tabular-nums">
                Thermospheric Drag: <strong className="font-mono text-zinc-200">{Number(dragScale).toFixed(2)}×</strong>
                {weather?.geomagnetic_scale ? ` (${weather.geomagnetic_scale})` : ""}
              </span>
            )}
            <span className="ml-auto font-mono text-[11px] text-zinc-500 tabular-nums">
              {formatUtcShort(liveMeta.fetched_at_utc)} · {scanData?.meta?.elapsed_ms ?? "—"} ms
            </span>
          </div>
        )}
      </section>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-rose-500/25 bg-rose-500/10 p-4 text-sm text-rose-200"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <div className="min-w-0">
            <p className="font-medium">Live scan failed</p>
            <p className="mt-0.5 text-xs text-rose-200/80">{error}</p>
          </div>
        </div>
      )}

      {/* Plain-English Summary Card (shown cleanly when Explain Mode is enabled) */}
      {plainMode && scanData && (
        <div className="rounded-xl border border-sky-400/20 bg-sky-500/[0.05] px-4 py-3 text-xs leading-relaxed text-zinc-200">
          <strong className="font-semibold text-sky-300">Plain-English Takeaway: </strong>
          {threat === "NOMINAL"
            ? `${target?.name || "Your spacecraft"} is flying safely right now. Out of ${summary?.screened_objects ?? conjunctions.length} nearby tracked debris pieces, the closest passes ${formatDistance(topConfirmation?.miss_distance ?? closest?.miss_distance)} away — well outside the 1 km danger zone.`
            : `Heads up: ${topConfirmation?.debris_id || closest?.debris_id} passes within ${formatDistance(topConfirmation?.miss_distance ?? closest?.miss_distance)} of ${target?.name || "the satellite"}. Our physics engine recommends a ${avoidance?.recommended?.label || "verified"} thruster burn to widen the safety margin.`}
        </div>
      )}

      {/* KPI Metrics Grid */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {[
          {
            label: "Closest Approach",
            tip: "The smallest predicted distance between your target satellite and any tracked debris piece during the scan window.",
            value: topConfirmation
              ? formatDistance(topConfirmation.miss_distance)
              : closest
                ? formatDistance(closest.miss_distance)
                : "—",
            sub: topConfirmation
              ? `${topConfirmation.debris_id} · RK45 ${formatDuration(topConfirmation.closest_time)}`
              : closest
                ? `${closest.debris_id} · ${formatDuration(closest.tca)}`
                : "Run live scan to compute TCA",
            icon: Compass,
          },
          {
            label: "Peak Collision Prob.",
            tip: "Estimated chance of impact accounting for orbit uncertainty (Chan 2D B-plane model). Above 1e-4 (1 in 10,000) typically warrants closer review.",
            value: topConfirmation?.collision_probability != null
              ? formatProbability(topConfirmation.collision_probability)
              : summary
                ? formatProbability(summary.max_probability)
                : "—",
            sub: topConfirmation?.encounter_type
              ? `Chan B-plane · ${topConfirmation.encounter_type} (${Math.round(topConfirmation.approach_angle_deg || 0)}°)`
              : "Chan 2D encounter-plane integral",
            icon: Activity,
          },
          {
            label: target ? `${target.name}` : "Target Telemetry",
            tip: "Current live altitude above Earth, orbital velocity, and geographic latitude/longitude directly beneath the spacecraft.",
            value: target?.orbital_elements
              ? `${target.orbital_elements.altitude_km.toFixed(1)} km`
              : "—",
            sub: target?.geodetic
              ? `${target.geodetic.latitude_deg.toFixed(2)}°, ${target.geodetic.longitude_deg.toFixed(2)}° · ${target.orbital_elements.speed_kms.toFixed(2)} km/s`
              : "Live SGP4 orbital altitude & ground point",
            icon: Satellite,
          },
          {
            label: "Assessment Status",
            tip: "Overall safety level: NOMINAL (>10 km clear), WATCH (<10 km), WARNING (<5 km), CRITICAL (<1 km or high collision probability).",
            value: scanData ? threat : "STANDBY",
            sub: avoidance?.verified
              ? `Best burn: ${avoidance.recommended.label} (+${formatDistance(avoidance.recommended.miss_gain_m)})`
              : `${confirmations.length} RK45 confirmations`,
            icon: ShieldCheck,
            badge: scanData ? threat : null,
          },
        ].map((kpi, idx) => {
          const Icon = kpi.icon;
          return (
            <motion.div
              key={kpi.label}
              custom={idx}
              initial="hidden"
              animate="show"
              variants={cardVariants}
              className="rounded-xl border border-white/8 bg-[#111114] p-4"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex min-w-0 items-center gap-1.5 text-xs font-medium text-zinc-400">
                  <span className="truncate">{kpi.label}</span>
                  <InfoTip title={kpi.label} text={kpi.tip} align={idx === 3 ? "right" : "left"} />
                </span>
                <Icon className="h-4 w-4 shrink-0 text-zinc-500" />
              </div>
              <div className="mt-2.5 flex items-baseline gap-2">
                {kpi.badge ? (
                  <span
                    className={`inline-flex items-center rounded-md border px-2 py-0.5 font-mono text-sm font-semibold ${threatBadgeClasses(kpi.badge)}`}
                  >
                    {kpi.value}
                  </span>
                ) : (
                  <span className="font-mono text-2xl font-semibold tracking-tight text-zinc-50 tabular-nums">
                    {kpi.value}
                  </span>
                )}
              </div>
              <p className="mt-1.5 truncate text-xs text-zinc-500">{kpi.sub}</p>
            </motion.div>
          );
        })}
      </div>

      {/* Main Split: 3D Propagated Orbit + RK45 Avoidance Maneuver */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="xl:col-span-7">
          <OrbitCanvas3D
            trajectories={scanData?.trajectories}
            targetName={target?.name || "ISS (ZARYA)"}
            selectedDebrisId={selectedDebrisId || closest?.debris_id}
            lookaheadSec={scanData?.meta?.lookahead || lookahead}
          />
        </div>

        {/* Physics-Verified Avoidance Recommendation */}
        <div className="flex flex-col rounded-xl border border-white/8 bg-[#111114] xl:col-span-5">
          <div className="flex items-center justify-between border-b border-white/8 px-4 py-3">
            <div>
              <h3 className="text-sm font-medium text-zinc-100">
                RK45-Verified Avoidance Maneuver
              </h3>
              <p className="text-xs text-zinc-400">
                Real RTN frame optimization verified by nonlinear propagation
              </p>
            </div>
            {avoidance?.verified && (
              <span className="inline-flex items-center gap-1 rounded-md border border-emerald-500/25 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                <CheckCircle2 className="h-3 w-3" />
                Verified
              </span>
            )}
          </div>

          {avoidance?.verified ? (
            <div className="flex flex-1 flex-col justify-between p-4 space-y-4">
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/8 bg-zinc-950/80 p-3">
                  <div>
                    <div className="text-[11px] uppercase tracking-wider text-zinc-500">
                      Recommended Burn · vs {avoidance.target_debris_id}
                    </div>
                    <div className="mt-0.5 font-mono text-base font-semibold text-zinc-50">
                      {avoidance.recommended.label}
                    </div>
                  </div>
                  <div className="text-right font-mono tabular-nums">
                    <div className="text-sm font-semibold text-sky-300">
                      Δv {avoidance.delta_v_ms.toFixed(2)} m/s
                    </div>
                    <div className="text-[11px] text-zinc-500">
                      Burn at {formatDuration(avoidance.burn_time_s)}
                    </div>
                  </div>
                </div>

                {/* Before vs After Comparison */}
                <div className="grid grid-cols-2 gap-2.5">
                  <div className="rounded-lg border border-white/8 bg-zinc-950/60 p-3">
                    <div className="text-[11px] text-zinc-500">Nominal Miss</div>
                    <div className="mt-1 font-mono text-base font-semibold text-zinc-300 tabular-nums">
                      {formatDistance(avoidance.nominal.miss_distance_m)}
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] text-zinc-500 tabular-nums">
                      Pc {formatProbability(avoidance.nominal.collision_probability)}
                    </div>
                  </div>

                  <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/[0.05] p-3">
                    <div className="text-[11px] text-emerald-300/80">Post-Burn Miss</div>
                    <div className="mt-1 font-mono text-base font-semibold text-emerald-300 tabular-nums">
                      {formatDistance(avoidance.recommended.miss_distance_m)}
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] text-emerald-300/80 tabular-nums">
                      Gain +{formatDistance(avoidance.recommended.miss_gain_m)}
                    </div>
                  </div>
                </div>

                {/* Perigee Safety & RTN vector */}
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-400">
                  <span>
                    Post-Burn Perigee:{" "}
                    <strong className="font-mono text-zinc-200 tabular-nums">
                      {avoidance.recommended.post_perigee_km?.toFixed(1)} km
                    </strong>
                  </span>
                  <span className={avoidance.recommended.perigee_safe ? "text-emerald-400" : "text-amber-400"}>
                    {avoidance.recommended.perigee_safe ? "Perigee Safe (≥ 160 km)" : "Low Perigee Warning"}
                  </span>
                </div>

                <p className="text-xs leading-relaxed text-zinc-400">{avoidance.rationale}</p>

                {/* Expandable Candidate Comparison */}
                <div>
                  <button
                    type="button"
                    onClick={() => setShowAllCandidates((v) => !v)}
                    className="inline-flex items-center gap-1 text-xs font-medium text-zinc-300 hover:text-white"
                  >
                    {showAllCandidates ? "Hide" : "Compare"} all {avoidance.candidates?.length || 0} RK45 candidate axes
                    {showAllCandidates ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                  </button>

                  {showAllCandidates && (
                    <div className="mt-2 space-y-1.5 rounded-lg border border-white/8 bg-zinc-950/70 p-2.5">
                      {(avoidance.candidates || []).map((c) => (
                        <div
                          key={c.axis}
                          className="flex items-center justify-between text-xs font-mono tabular-nums"
                        >
                          <span className="text-zinc-300">{c.label}</span>
                          <span className={c.miss_gain_m >= 0 ? "text-emerald-400" : "text-rose-400"}>
                            {c.miss_gain_m >= 0 ? "+" : ""}
                            {formatDistance(c.miss_gain_m)}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <button
                  type="button"
                  onClick={handleExportCdm}
                  className="inline-flex h-9 w-full items-center justify-center gap-1.5 rounded-lg border border-white/10 bg-zinc-950 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800"
                >
                  {cdmExported ? (
                    <>
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                      CDM Downloaded
                    </>
                  ) : (
                    <>
                      <Download className="h-3.5 w-3.5" />
                      Export CCSDS CDM
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() =>
                    onInspectInWorkbench?.({
                      targetNoradId: target?.norad_id,
                      debrisNoradId: avoidance.target_norad_id,
                      debrisName: avoidance.target_debris_id,
                    })
                  }
                  className="inline-flex h-9 w-full items-center justify-center gap-1.5 rounded-lg border border-white/10 bg-zinc-900 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800"
                >
                  Workbench
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
              <RefreshCw className="h-6 w-6 text-zinc-600" />
              <p className="mt-3 text-sm font-medium text-zinc-300">No active conjunction maneuver</p>
              <p className="mt-1 max-w-xs text-xs text-zinc-500">
                Execute a Live Scan to automatically test all 6 RTN axes plus gradient-optimal burns against the closest tracked object.
              </p>
            </div>
          )}
        </div>
      </div>

      {/* 2D B-Plane Encounter Bullseye (NASA CARA / ESA style covariance + burn shift) */}
      {(avoidance?.nominal?.b_plane || topConfirmation?.b_plane) && (
        <BPlaneBullseye
          nominalBPlane={avoidance?.nominal?.b_plane || topConfirmation?.b_plane}
          candidates={avoidance?.candidates || []}
          recommendedAxis={avoidance?.recommended?.axis || null}
          nominalMissM={avoidance?.nominal?.miss_distance_m ?? topConfirmation?.miss_distance}
          debrisName={avoidance?.target_debris_id || topConfirmation?.debris_id || "Debris"}
        />
      )}

      {/* Engine-2 RK45 Confirmations Strip (when available) */}
      {confirmations.length > 0 && (
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-medium text-zinc-100">
              Engine-2 RK45 High-Fidelity Confirmations
            </h3>
            <span className="text-xs text-zinc-500">
              J2/J3/J4 + Drag + SRP + Sun/Moon 3rd-Body
            </span>
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
            {confirmations.map((c) => (
              <div
                key={c.debris_id}
                onClick={() => setSelectedDebrisId(c.debris_id)}
                className={`cursor-pointer rounded-xl border bg-[#111114] p-4 transition ${
                  selectedDebrisId === c.debris_id
                    ? "border-sky-400/50 bg-[#14161c]"
                    : "border-white/8 hover:border-white/15"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium text-zinc-100">{c.debris_id}</div>
                    <div className="font-mono text-[11px] text-zinc-500">
                      {c.norad_id ? `NORAD ${c.norad_id}` : "Custom"} · {c.encounter_type || "encounter"}
                    </div>
                  </div>
                  <span
                    className={`rounded-md border px-2 py-0.5 font-mono text-[11px] font-medium ${threatBadgeClasses(c.threat_level)}`}
                  >
                    {c.threat_level || "NOMINAL"}
                  </span>
                </div>

                <div className="mt-3 grid grid-cols-3 gap-2 border-t border-white/6 pt-3 font-mono text-xs tabular-nums">
                  <div>
                    <div className="text-[10px] uppercase text-zinc-500">Miss</div>
                    <div className="mt-0.5 font-medium text-zinc-100">{formatDistance(c.miss_distance)}</div>
                  </div>
                  <div>
                    <div className="text-[10px] uppercase text-zinc-500">Rel Vel</div>
                    <div className="mt-0.5 font-medium text-zinc-200">{formatSpeed(c.relative_velocity)}</div>
                  </div>
                  <div>
                    <div className="text-[10px] uppercase text-zinc-500">TCA</div>
                    <div className="mt-0.5 font-medium text-zinc-200">{formatDuration(c.closest_time)}</div>
                  </div>
                </div>

                {c.miss_rtn_m && (
                  <div className="mt-2.5 flex items-center justify-between rounded-md bg-zinc-950/70 px-2.5 py-1.5 font-mono text-[11px] text-zinc-400 tabular-nums">
                    <span>R: {formatDistance(c.miss_rtn_m.radial)}</span>
                    <span>T: {formatDistance(c.miss_rtn_m.along_track)}</span>
                    <span>N: {formatDistance(c.miss_rtn_m.cross_track)}</span>
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Responsive Screened Conjunctions Table (modern-web-guidance: responsive-table) */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-medium text-zinc-100">
              Top Screened Conjunctions ({conjunctions.length})
            </h3>
            <p className="text-xs text-zinc-500">
              Click any row to highlight its 3D orbit or launch custom analysis
            </p>
          </div>
        </div>

        {conjunctions.length > 0 ? (
          <div
            tabIndex={0}
            role="region"
            aria-label="Top screened orbital conjunctions"
            className="sl-table-wrap sl-scroller"
          >
            <table className="sl-table">
              <thead>
                <tr>
                  <th>Object</th>
                  <th>NORAD</th>
                  <th>Miss Distance</th>
                  <th>TCA</th>
                  <th>Rel. Speed</th>
                  <th>Geometry</th>
                  <th>Risk Score</th>
                  <th>Status</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {conjunctions.map((row) => {
                  const isSel = selectedDebrisId === row.debris_id;
                  return (
                    <tr
                      key={`${row.debris_id}-${row.norad_id}`}
                      data-selected={isSel ? "true" : "false"}
                      onClick={() => setSelectedDebrisId(row.debris_id)}
                      className="cursor-pointer"
                    >
                      <th scope="row">
                        <div className="flex flex-col">
                          <span>{row.debris_id}</span>
                          {row.source_group && (
                            <span className="font-mono text-[11px] font-normal text-zinc-500">
                              {row.source_group}
                            </span>
                          )}
                        </div>
                      </th>
                      <td data-label="NORAD" className="font-mono text-zinc-400 tabular-nums">
                        {row.norad_id || "—"}
                      </td>
                      <td data-label="Miss Distance" className="font-mono font-medium text-zinc-100 tabular-nums">
                        {formatDistance(row.miss_distance)}
                      </td>
                      <td data-label="TCA" className="font-mono text-zinc-300 tabular-nums">
                        {formatDuration(row.tca)}
                      </td>
                      <td data-label="Rel. Speed" className="font-mono text-zinc-300 tabular-nums">
                        {formatSpeed(row.relative_velocity)}
                      </td>
                      <td data-label="Geometry" className="text-zinc-400 capitalize">
                        {row.encounter_type || "—"}
                        {row.approach_angle_deg != null ? ` (${Math.round(row.approach_angle_deg)}°)` : ""}
                      </td>
                      <td data-label="Risk Score" className="font-mono text-zinc-300 tabular-nums">
                        {formatProbability(row.probability)}
                      </td>
                      <td data-label="Status">
                        <span
                          className={`inline-flex rounded-md border px-2 py-0.5 font-mono text-[11px] font-medium ${threatBadgeClasses(row.threat_level)}`}
                        >
                          {row.threat_level || "NOMINAL"}
                        </span>
                      </td>
                      <td data-label="Action">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onInspectInWorkbench?.({
                              targetNoradId: target?.norad_id,
                              debrisNoradId: row.norad_id,
                              debrisName: row.debris_id,
                            });
                          }}
                          className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-zinc-900 px-2 py-1 text-[11px] font-medium text-zinc-200 transition hover:bg-zinc-800"
                        >
                          Analyze
                          <ArrowUpRight className="h-3 w-3" />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="rounded-xl border border-dashed border-white/10 bg-[#111114]/60 p-8 text-center">
            <p className="text-sm text-zinc-300">No conjunction records yet</p>
            <p className="mt-1 text-xs text-zinc-500">
              Press <span className="font-medium text-zinc-200">Run Live Scan</span> above to fetch fresh CelesTrak orbital catalogs and run the engine.
            </p>
          </div>
        )}
      </section>
    </div>
  );
}
