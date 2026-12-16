import React, { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import {
  Activity,
  Compass,
  FlaskConical,
  HelpCircle,
  Menu,
  Orbit,
  Radar,
  RefreshCw,
  Satellite,
  Search,
  Settings,
  Sun,
} from "lucide-react";

import { api, getApiBase, setApiBase } from "./lib/api";
import { MobileNavDrawer } from "./components/MobileNavDrawer";
import { MissionGuideDialog } from "./components/MissionGuideDialog";
import { CommandPalette } from "./components/CommandPalette";
import { LiveScanView } from "./components/LiveScanView";
import { DeepSpaceView } from "./components/DeepSpaceView";
import { SpaceEventsView } from "./components/SpaceEventsView";
import { WorkbenchView } from "./components/WorkbenchView";

const NAV_ITEMS = [
  { id: "live-scan", label: "Live Scan", desc: "CelesTrak · Engine-1/2", icon: Radar },
  { id: "deep-space", label: "Deep Space", desc: "Voyager 1/2 · JWST · ISS", icon: Compass },
  { id: "space-events", label: "Weather & Events", desc: "NOAA · Launches · NEOs", icon: Sun },
  { id: "workbench", label: "Workbench", desc: "Avoidance · Monte Carlo", icon: FlaskConical },
];

export default function App() {
  const [activeView, setActiveView] = useState("live-scan");
  const [apiBase, setApiBaseState] = useState(getApiBase);
  const [apiInput, setApiInput] = useState(getApiBase);
  const [showApiConfig, setShowApiConfig] = useState(false);
  const [backendOnline, setBackendOnline] = useState(null);

  const [catalogMeta, setCatalogMeta] = useState(null);
  const [scanData, setScanData] = useState(null);
  const [scanLoading, setScanLoading] = useState(false);
  const [scanError, setScanError] = useState("");

  const [spaceOverview, setSpaceOverview] = useState(null);
  const [spaceLoading, setSpaceLoading] = useState(false);
  const [dsnLoading, setDsnLoading] = useState(false);

  const [workbenchPrefill, setWorkbenchPrefill] = useState(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [plainMode, setPlainMode] = useState(false);
  const drawerRef = useRef(null);
  const guideRef = useRef(null);
  const paletteRef = useRef(null);

  const checkHealthAndBootstrap = useCallback(
    async (base) => {
      try {
        await api.health(base);
        setBackendOnline(true);
      } catch {
        setBackendOnline(false);
        return;
      }

      // Fetch catalog metadata and Space Lab overview concurrently
      api
        .getLiveGroups(base)
        .then((res) => setCatalogMeta(res))
        .catch(() => {});

      setSpaceLoading(true);
      api
        .getSpaceOverview(false, base)
        .then((res) => setSpaceOverview(res))
        .catch(() => {})
        .finally(() => setSpaceLoading(false));
    },
    [],
  );

  useEffect(() => {
    checkHealthAndBootstrap(apiBase);
  }, [apiBase, checkHealthAndBootstrap]);

  const handleRunLiveScan = async (options) => {
    setScanLoading(true);
    setScanError("");
    try {
      const res = await api.runLiveScan(options, apiBase);
      setScanData(res);
      setBackendOnline(true);
      // Sync space weather from live scan if returned
      if (res?.space_weather) {
        setSpaceOverview((prev) =>
          prev ? { ...prev, weather: res.space_weather } : prev,
        );
      }
    } catch (err) {
      setScanError(err.message || "Live scan failed. Ensure FastAPI backend is running.");
    } finally {
      setScanLoading(false);
    }
  };

  const handleRefreshSpaceOverview = async (forceRefresh = true) => {
    setSpaceLoading(true);
    try {
      const res = await api.getSpaceOverview(forceRefresh, apiBase);
      setSpaceOverview(res);
      setBackendOnline(true);
    } catch {
      // keep existing data on transient error
    } finally {
      setSpaceLoading(false);
    }
  };

  const handleRefreshDsn = async () => {
    setDsnLoading(true);
    try {
      const fresh = await api.getDsnLive(true, apiBase);
      setSpaceOverview((prev) => ({ ...(prev || {}), dsn: fresh }));
    } catch {
      // keep previous dsn state on transient error
    } finally {
      setDsnLoading(false);
    }
  };

  const handleSaveApiBase = (e) => {
    e.preventDefault();
    const cleaned = apiInput.trim().replace(/\/+$/, "");
    setApiBase(cleaned);
    setApiBaseState(cleaned || getApiBase());
    setShowApiConfig(false);
  };

  const handleSelectView = (viewId) => {
    setActiveView(viewId);
    drawerRef.current?.close();
  };

  const handleInspectInWorkbench = (prefill) => {
    setWorkbenchPrefill(prefill);
    setActiveView("workbench");
  };

  const weatherBadge = spaceOverview?.weather;
  const voyager1 = spaceOverview?.missions?.missions?.find((m) => m.id === "voyager-1");

  const navContent = (
    <div className="flex h-full flex-col justify-between gap-6">
      <div className="space-y-6">
        {/* Primary Navigation (<nav> with aria-current="page", per modern-web-guidance) */}
        <nav aria-label="Space Lab sections" className="space-y-1">
          <div className="px-2.5 pb-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            Workspace
          </div>
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={active ? "page" : undefined}
                onClick={() => handleSelectView(item.id)}
                className={`relative flex w-full items-center gap-3 rounded-lg px-2.5 py-2 text-left transition ${
                  active
                    ? "text-zinc-50"
                    : "text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="active-nav-pill"
                    transition={{ type: "spring", stiffness: 420, damping: 34 }}
                    className="absolute inset-0 rounded-lg border border-white/10 bg-zinc-900"
                  />
                )}
                <Icon className="relative z-10 h-4 w-4 shrink-0" />
                <div className="relative z-10 min-w-0">
                  <div className="text-sm font-medium leading-tight">{item.label}</div>
                  <div className="truncate text-[11px] text-zinc-500">{item.desc}</div>
                </div>
              </button>
            );
          })}
        </nav>

        {/* Live Telemetry Snapshot in Sidebar */}
        <div className="space-y-2.5 rounded-xl border border-white/8 bg-[#111114] p-3.5">
          <div className="flex items-center justify-between text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            <span>Live Telemetry</span>
            <Activity className="h-3.5 w-3.5 text-zinc-500" />
          </div>

          <div className="space-y-2 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-zinc-400">API Engine</span>
              <span className="inline-flex items-center gap-1.5 font-mono text-[11px]">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    backendOnline === true
                      ? "bg-emerald-400"
                      : backendOnline === false
                        ? "bg-rose-400"
                        : "bg-zinc-500"
                  }`}
                />
                {backendOnline === true ? "Online" : backendOnline === false ? "Offline" : "Checking"}
              </span>
            </div>

            <div className="flex items-center justify-between">
              <span className="text-zinc-400">NOAA Kp / Drag</span>
              <span className="font-mono text-[11px] text-zinc-200 tabular-nums">
                {weatherBadge
                  ? `Kp ${weatherBadge.kp_index} · ${Number(weatherBadge.leo_drag_model?.drag_density_scale || 1).toFixed(2)}×`
                  : "—"}
              </span>
            </div>

            <div className="flex items-center justify-between">
              <span className="text-zinc-400">Voyager 1</span>
              <span className="font-mono text-[11px] text-sky-300 tabular-nums">
                {voyager1 ? `${voyager1.telemetry.earth_distance_au.toFixed(2)} AU` : "—"}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Footer Endpoint Toggle */}
      <div className="border-t border-white/8 pt-3">
        <button
          type="button"
          onClick={() => setShowApiConfig((v) => !v)}
          className="flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-xs text-zinc-400 transition hover:bg-white/[0.04] hover:text-zinc-200"
        >
          <span className="inline-flex items-center gap-2">
            <Settings className="h-3.5 w-3.5" />
            API Endpoint
          </span>
          <span className="max-w-[120px] truncate font-mono text-[10px] text-zinc-500">
            {apiBase.replace(/^https?:\/\//, "")}
          </span>
        </button>

        {showApiConfig && (
          <form onSubmit={handleSaveApiBase} className="mt-2 space-y-2 px-1">
            <input
              type="url"
              value={apiInput}
              onChange={(e) => setApiInput(e.target.value)}
              placeholder="http://127.0.0.1:8000"
              className="h-8 w-full rounded-md border border-white/10 bg-zinc-950 px-2.5 font-mono text-[11px] text-zinc-100 focus:border-sky-400/60 focus:outline-none"
            />
            <button
              type="submit"
              className="h-7 w-full rounded-md bg-zinc-200 text-xs font-medium text-zinc-950 transition hover:bg-white"
            >
              Save &amp; Reconnect
            </button>
          </form>
        )}
      </div>
    </div>
  );

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen bg-[#09090b] text-zinc-100">
        {/* Global Ctrl+K / Cmd+K Mission Command Palette */}
        <CommandPalette
          ref={paletteRef}
          plainMode={plainMode}
          onNavigate={(view) => setActiveView(view)}
          onQuickScan={(noradId) => {
            setActiveView("live-scan");
            handleRunLiveScan({ target_norad_id: noradId, force_refresh: true });
          }}
          onRefreshFeeds={() => handleRefreshSpaceOverview(true)}
          onTogglePlainMode={setPlainMode}
          onOpenGuide={() => guideRef.current?.open()}
        />

        {/* Native <dialog> Mission Guide & Plain-English Glossary */}
        <MissionGuideDialog
          ref={guideRef}
          plainMode={plainMode}
          onTogglePlainMode={setPlainMode}
        />

        {/* Native <dialog> swipe-snap Mobile Navigation Drawer */}
        <MobileNavDrawer
          ref={drawerRef}
          id="mobile-nav-drawer"
          onOpenChange={setDrawerOpen}
          title="SpaceDeb Lab"
        >
          {navContent}
        </MobileNavDrawer>

        <div className="mx-auto flex min-h-screen max-w-[1600px]">
          {/* Desktop Persistent Sidebar */}
          <aside className="hidden w-64 shrink-0 border-r border-white/8 bg-[#0b0b0e] lg:flex lg:flex-col">
            <div className="flex h-14 items-center gap-2.5 border-b border-white/8 px-5">
              <div className="flex h-7 w-7 items-center justify-center rounded-md border border-white/12 bg-zinc-900 text-sky-400">
                <Orbit className="h-4 w-4" />
              </div>
              <div className="min-w-0">
                <div className="text-sm font-semibold tracking-tight text-zinc-50">
                  SpaceDeb Lab
                </div>
                <div className="text-[10px] text-zinc-500">Orbital Mechanics &amp; Space</div>
              </div>
            </div>
            <div className="flex-1 overflow-y-auto p-3.5">{navContent}</div>
          </aside>

          {/* Main Column */}
          <div className="flex min-w-0 flex-1 flex-col">
            {/* Top Utility Header */}
            <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-3 border-b border-white/8 bg-[#09090b]/85 px-4 backdrop-blur-md sm:px-6">
              <div className="flex items-center gap-3 min-w-0">
                <button
                  type="button"
                  onClick={() => drawerRef.current?.open()}
                  aria-label="Open navigation menu"
                  aria-expanded={drawerOpen}
                  aria-controls="mobile-nav-drawer"
                  className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-white/10 bg-zinc-900 text-zinc-300 transition hover:bg-zinc-800 lg:hidden"
                >
                  <Menu className="h-4 w-4" />
                </button>

                <div className="flex items-center gap-2 min-w-0">
                  <span className="truncate text-sm font-medium text-zinc-100">
                    {NAV_ITEMS.find((n) => n.id === activeView)?.label}
                  </span>
                  <span className="hidden text-zinc-600 sm:inline">/</span>
                  <span className="hidden truncate text-xs text-zinc-500 sm:inline">
                    {NAV_ITEMS.find((n) => n.id === activeView)?.desc}
                  </span>
                </div>
              </div>

              <div className="flex items-center gap-2">
                {backendOnline === false && (
                  <span className="hidden rounded-md border border-rose-500/25 bg-rose-500/10 px-2.5 py-1 text-xs text-rose-300 sm:inline-flex">
                    Backend Offline ({apiBase})
                  </span>
                )}

                <button
                  type="button"
                  onClick={() => paletteRef.current?.open()}
                  aria-label="Open command palette"
                  className="inline-flex h-8 items-center gap-2 rounded-md border border-white/10 bg-zinc-900 px-2.5 text-xs text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100"
                >
                  <Search className="h-3.5 w-3.5" />
                  <span className="hidden md:inline">Search…</span>
                  <kbd className="hidden rounded border border-white/10 bg-zinc-950 px-1 py-0.5 font-mono text-[10px] text-zinc-500 sm:inline">
                    ⌘K
                  </kbd>
                </button>

                <button
                  type="button"
                  onClick={() => guideRef.current?.open()}
                  aria-label="Open Space Lab guide and plain-English glossary"
                  className={`inline-flex h-8 items-center gap-1.5 rounded-md border px-2.5 text-xs font-medium transition ${
                    plainMode
                      ? "border-sky-400/40 bg-sky-500/12 text-sky-200 hover:bg-sky-500/20"
                      : "border-white/10 bg-zinc-900 text-zinc-300 hover:bg-zinc-800 hover:text-white"
                  }`}
                >
                  <HelpCircle className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">{plainMode ? "Guide · Plain On" : "Guide"}</span>
                </button>

                <button
                  type="button"
                  onClick={() => handleRefreshSpaceOverview(true)}
                  disabled={spaceLoading}
                  aria-label="Refresh Space Lab feeds"
                  className="inline-flex h-8 items-center gap-1.5 rounded-md border border-white/10 bg-zinc-900 px-2.5 text-xs font-medium text-zinc-300 transition hover:bg-zinc-800 hover:text-white disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${spaceLoading ? "animate-spin" : ""}`} />
                  <span className="hidden sm:inline">Sync Feeds</span>
                </button>

                {activeView !== "live-scan" && (
                  <button
                    type="button"
                    onClick={() => {
                      setActiveView("live-scan");
                      handleRunLiveScan({ force_refresh: true });
                    }}
                    disabled={scanLoading}
                    className="inline-flex h-8 items-center gap-1.5 rounded-md bg-zinc-50 px-3 text-xs font-medium text-zinc-950 transition hover:bg-zinc-200 disabled:opacity-60"
                  >
                    <Satellite className="h-3.5 w-3.5" />
                    Quick Live Scan
                  </button>
                )}
              </div>
            </header>

            {/* Animated View Container */}
            <main className="mx-auto w-full max-w-[1360px] flex-1 p-4 sm:p-6">
              <AnimatePresence mode="wait">
                <motion.div
                  key={activeView}
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
                >
                  {activeView === "live-scan" && (
                    <LiveScanView
                      scanData={scanData}
                      loading={scanLoading}
                      error={scanError}
                      catalogMeta={catalogMeta}
                      apiBase={apiBase}
                      plainMode={plainMode}
                      onRunScan={handleRunLiveScan}
                      onInspectInWorkbench={handleInspectInWorkbench}
                    />
                  )}

                  {activeView === "deep-space" && (
                    <DeepSpaceView
                      missionsData={spaceOverview?.missions}
                      dsnData={spaceOverview?.dsn}
                      orreryData={spaceOverview?.orrery}
                      apiBase={apiBase}
                      loading={spaceLoading}
                      dsnLoading={dsnLoading}
                      plainMode={plainMode}
                      onRefresh={() => handleRefreshSpaceOverview(true)}
                      onRefreshDsn={handleRefreshDsn}
                    />
                  )}

                  {activeView === "space-events" && (
                    <SpaceEventsView
                      weather={spaceOverview?.weather}
                      eventsData={spaceOverview?.events}
                      apiBase={apiBase}
                      loading={spaceLoading}
                      plainMode={plainMode}
                      onRefresh={() => handleRefreshSpaceOverview(true)}
                    />
                  )}

                  {activeView === "workbench" && (
                    <WorkbenchView
                      apiBase={apiBase}
                      prefill={workbenchPrefill}
                      scanData={scanData}
                      spaceOverview={spaceOverview}
                    />
                  )}
                </motion.div>
              </AnimatePresence>
            </main>
          </div>
        </div>
      </div>
    </MotionConfig>
  );
}
