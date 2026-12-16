import React, { useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import {
  Compass,
  FlaskConical,
  HelpCircle,
  Radar,
  RefreshCw,
  Satellite,
  Search,
  Sparkles,
  Sun,
} from "lucide-react";

/**
 * Global Ctrl+K / Cmd+K Mission Command Palette built on native modal <dialog closedby="any">.
 * Lets users jump to any Space Lab view, run featured satellite scans, toggle Plain-English
 * mode, or type any 4-6 digit NORAD ID to trigger an instant Live Scan.
 */
export const CommandPalette = React.forwardRef(function CommandPalette(
  { onNavigate, onQuickScan, onRefreshFeeds, onTogglePlainMode, onOpenGuide, plainMode },
  ref,
) {
  const dialogRef = useRef(null);
  const inputRef = useRef(null);
  const [query, setQuery] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);

  const open = () => {
    const dlg = dialogRef.current;
    if (!dlg || dlg.open) return;
    setQuery("");
    setActiveIdx(0);
    dlg.showModal();
    requestAnimationFrame(() => inputRef.current?.focus());
  };

  const close = () => {
    const dlg = dialogRef.current;
    if (dlg && dlg.open) dlg.close();
  };

  useImperativeHandle(ref, () => ({ open, close }));

  // Global Ctrl+K / Cmd+K shortcut
  useEffect(() => {
    const onKeyDown = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (dialogRef.current?.open) close();
        else open();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  // Safari light-dismiss fallback for browsers without HTMLDialogElement.prototype.closedBy
  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg || "closedBy" in HTMLDialogElement.prototype) return;
    const outside = (e) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let downOut = false;
    const onDown = (e) => {
      downOut = outside(e);
    };
    const onUp = (e) => {
      if (downOut && outside(e)) close();
    };
    dlg.addEventListener("pointerdown", onDown);
    dlg.addEventListener("pointerup", onUp);
    return () => {
      dlg.removeEventListener("pointerdown", onDown);
      dlg.removeEventListener("pointerup", onUp);
    };
  }, []);

  const baseCommands = useMemo(
    () => [
      {
        id: "scan-iss",
        group: "Live Scans",
        label: "Run Live Scan · ISS (NORAD 25544)",
        hint: "Fresh CelesTrak + RK45",
        icon: Radar,
        run: () => onQuickScan(25544),
      },
      {
        id: "scan-tiangong",
        group: "Live Scans",
        label: "Run Live Scan · Tiangong CSS (NORAD 48274)",
        hint: "390 km crewed station",
        icon: Satellite,
        run: () => onQuickScan(48274),
      },
      {
        id: "scan-hubble",
        group: "Live Scans",
        label: "Run Live Scan · Hubble Telescope (NORAD 20580)",
        hint: "525 km space telescope",
        icon: Satellite,
        run: () => onQuickScan(20580),
      },
      {
        id: "scan-noaa20",
        group: "Live Scans",
        label: "Run Live Scan · NOAA 20 (NORAD 43013)",
        hint: "830 km polar congested shell",
        icon: Satellite,
        run: () => onQuickScan(43013),
      },
      {
        id: "nav-live",
        group: "Navigation",
        label: "Go to Live Conjunction Scan & 3D Orbit Viewer",
        hint: "Engine-1 / Engine-2",
        icon: Radar,
        run: () => onNavigate("live-scan"),
      },
      {
        id: "nav-deep",
        group: "Navigation",
        label: "Go to Deep Space · Solar System Orrery, Voyager, DSN & ISS Passes",
        hint: "JPL Ephemeris + NASA DSN",
        icon: Compass,
        run: () => onNavigate("deep-space"),
      },
      {
        id: "nav-weather",
        group: "Navigation",
        label: "Go to Space Weather, LEO Congestion Shells & Launches",
        hint: "NOAA + Kessler Analyzer",
        icon: Sun,
        run: () => onNavigate("space-events"),
      },
      {
        id: "nav-workbench",
        group: "Navigation",
        label: "Go to Analysis Workbench · Avoidance, Trade-Space & Monte Carlo",
        hint: "RK45 + Mission AI",
        icon: FlaskConical,
        run: () => onNavigate("workbench"),
      },
      {
        id: "toggle-plain",
        group: "Preferences",
        label: plainMode ? "Disable Plain-English Summaries" : "Enable Plain-English Summaries",
        hint: "Human-friendly telemetry notes",
        icon: Sparkles,
        run: () => onTogglePlainMode(!plainMode),
      },
      {
        id: "open-guide",
        group: "Preferences",
        label: "Open Space Lab Quick Guide & Glossary",
        hint: "30-second tour",
        icon: HelpCircle,
        run: () => onOpenGuide(),
      },
      {
        id: "sync-feeds",
        group: "Actions",
        label: "Refresh All Live Space Feeds (NOAA, DSN, Launches, NEOs)",
        hint: "Force live sync",
        icon: RefreshCw,
        run: () => onRefreshFeeds(),
      },
    ],
    [onNavigate, onQuickScan, onRefreshFeeds, onTogglePlainMode, onOpenGuide, plainMode],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = q
      ? baseCommands.filter(
          (c) =>
            c.label.toLowerCase().includes(q) ||
            c.hint.toLowerCase().includes(q) ||
            c.group.toLowerCase().includes(q),
        )
      : baseCommands;

    // If user typed a valid NORAD catalog number, offer instant live scan at the top!
    if (/^\d{4,6}$/.test(q)) {
      const nid = Number(q);
      return [
        {
          id: `custom-norad-${nid}`,
          group: "Direct NORAD Scan",
          label: `Run Live Scan on NORAD #${nid}`,
          hint: "Fetch fresh live TLE & screen",
          icon: Radar,
          run: () => onQuickScan(nid),
        },
        ...list,
      ];
    }
    return list;
  }, [query, baseCommands, onQuickScan]);

  const safeIdx = Math.min(activeIdx, Math.max(0, filtered.length - 1));

  const execute = (item) => {
    if (!item) return;
    close();
    item.run();
  };

  const handleKeyDown = (e) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActiveIdx((i) => (filtered.length ? (i + 1) % filtered.length : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActiveIdx((i) => (filtered.length ? (i - 1 + filtered.length) % filtered.length : 0));
    } else if (e.key === "Enter") {
      e.preventDefault();
      execute(filtered[safeIdx]);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      closedby="any"
      aria-labelledby="cmd-palette-title"
      className="m-auto mt-[12vh] w-[min(36rem,calc(100vw-2rem))] overflow-hidden rounded-xl border border-white/12 bg-[#111114] p-0 text-zinc-100 shadow-2xl backdrop:bg-black/65 backdrop:backdrop-blur-xs"
    >
      <h1 id="cmd-palette-title" className="sr-only">
        SpaceDeb Lab Command Palette
      </h1>

      <div className="flex items-center gap-2.5 border-b border-white/8 px-3.5 py-3">
        <Search className="h-4 w-4 shrink-0 text-zinc-500" />
        <input
          ref={inputRef}
          type="text"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setActiveIdx(0);
          }}
          onKeyDown={handleKeyDown}
          autoFocus
          placeholder="Search commands, views, or type any NORAD ID (e.g. 20580)…"
          className="w-full bg-transparent text-sm text-zinc-100 placeholder:text-zinc-500 focus:outline-none"
        />
        <kbd className="rounded border border-white/10 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-500">
          ESC
        </kbd>
      </div>

      <div className="sl-scroller max-h-[340px] overflow-y-auto p-1.5">
        {filtered.length === 0 ? (
          <div className="py-8 text-center text-xs text-zinc-500">
            No matching commands. Type a 5-digit NORAD ID to launch a live scan.
          </div>
        ) : (
          filtered.map((item, idx) => {
            const Icon = item.icon;
            const active = idx === safeIdx;
            return (
              <button
                key={item.id}
                type="button"
                onMouseEnter={() => setActiveIdx(idx)}
                onClick={() => execute(item)}
                className={`flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2 text-left text-xs transition ${
                  active ? "bg-zinc-800/90 text-zinc-50" : "text-zinc-300 hover:bg-zinc-900"
                }`}
              >
                <span className="flex min-w-0 items-center gap-2.5">
                  <Icon className={`h-3.5 w-3.5 shrink-0 ${active ? "text-sky-400" : "text-zinc-500"}`} />
                  <span className="truncate font-medium">{item.label}</span>
                </span>
                <span className="shrink-0 font-mono text-[10px] text-zinc-500">{item.hint}</span>
              </button>
            );
          })
        )}
      </div>
    </dialog>
  );
});
