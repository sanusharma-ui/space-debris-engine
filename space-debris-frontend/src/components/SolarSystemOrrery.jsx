import React, { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import { InfoTip } from "./InfoTip";

const WARP_OPTIONS = [
  { label: "Live", daysPerSec: 0 },
  { label: "5d/s", daysPerSec: 5 },
  { label: "30d/s", daysPerSec: 30 },
  { label: "120d/s", daysPerSec: 120 },
];

const AU_KM = 149597870.7;

/**
 * Interactive JPL "Eyes on the Solar System"-style Orrery Canvas.
 * Supports Inner System (Mercury..Mars + JWST + Parker Solar Probe) and
 * Outer/Interstellar (all 8 planets + Kuiper Belt + Heliopause + New Horizons + Voyager 1/2),
 * with real Keplerian time-warp animation and click-to-inspect telemetry.
 */
export function SolarSystemOrrery({ orreryData, plainMode = false }) {
  const containerRef = useRef(null);
  const canvasRef = useRef(null);

  const [scaleMode, setScaleMode] = useState("inner"); // "inner" | "outer"
  const [warpDaysPerSec, setWarpDaysPerSec] = useState(5);
  const [isPlaying, setIsPlaying] = useState(true);
  const [selectedId, setSelectedId] = useState("voyager-1");
  const [simDaysOffset, setSimDaysOffset] = useState(0);
  const [mountMs] = useState(() => Date.now());

  const offsetRef = useRef(0);
  const warpRef = useRef(warpDaysPerSec);
  const playingRef = useRef(isPlaying);
  const hitTargetsRef = useRef([]);

  useEffect(() => {
    warpRef.current = warpDaysPerSec;
  }, [warpDaysPerSec]);

  useEffect(() => {
    playingRef.current = isPlaying;
  }, [isPlaying]);

  const planets = useMemo(() => orreryData?.planets || [], [orreryData]);
  const spacecraft = useMemo(() => orreryData?.spacecraft || [], [orreryData]);
  const allBodies = useMemo(() => [...planets, ...spacecraft], [planets, spacecraft]);

  const selectedBody =
    allBodies.find((b) => b.id === selectedId) ||
    spacecraft[0] ||
    planets[2] ||
    null;

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;

    let width = container.clientWidth || 680;
    let height = container.clientHeight || 390;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    const resize = () => {
      width = container.clientWidth || 680;
      height = container.clientHeight || 390;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    let rafId = 0;
    let lastTs = performance.now();
    let labelThrottle = 0;

    // Smooth logarithmic radial mapping for Outer / Interstellar view (0.3 AU -> 185 AU)
    const mapRadius = (au, maxPx) => {
      if (scaleMode === "inner") {
        return (au / 1.85) * maxPx;
      }
      // Log scale lets Mercury, Earth, Jupiter, Neptune, Kuiper Belt, Heliopause, and Voyager 1 all read cleanly
      return (Math.log10(1 + au * 2.2) / Math.log10(1 + 185 * 2.2)) * maxPx;
    };

    const render = (now) => {
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;

      if (playingRef.current && warpRef.current > 0 && !reducedMotion) {
        offsetRef.current += dt * warpRef.current;
        labelThrottle += dt;
        if (labelThrottle >= 0.12) {
          labelThrottle = 0;
          setSimDaysOffset(Math.round(offsetRef.current));
        }
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const cx = width * 0.5;
      const cy = height * 0.5;
      const maxPx = Math.min(width, height) * 0.44;
      const simDays = offsetRef.current;
      const hits = [];

      // Outer view cosmic landmarks: Kuiper Belt & Heliopause
      if (scaleMode === "outer") {
        const kbInner = mapRadius(30, maxPx);
        const kbOuter = mapRadius(50, maxPx);
        ctx.beginPath();
        ctx.arc(cx, cy, (kbInner + kbOuter) / 2, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(161, 161, 170, 0.09)";
        ctx.lineWidth = Math.max(2, kbOuter - kbInner);
        ctx.stroke();

        const helioR = mapRadius(120, maxPx);
        ctx.beginPath();
        ctx.arc(cx, cy, helioR, 0, Math.PI * 2);
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(56, 189, 248, 0.22)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.font = '500 10px ui-monospace, SFMono-Regular, monospace';
        ctx.fillStyle = "rgba(125, 211, 252, 0.65)";
        ctx.fillText("Heliopause (~120 AU)", cx + 6, cy - helioR + 12);

        const ldR = mapRadius(173.14, maxPx);
        if (ldR <= maxPx * 1.03) {
          ctx.beginPath();
          ctx.arc(cx, cy, ldR, 0, Math.PI * 2);
          ctx.setLineDash([2, 4]);
          ctx.strokeStyle = "rgba(255, 255, 255, 0.12)";
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = "rgba(161, 161, 170, 0.65)";
          ctx.fillText("1 Light-Day (173 AU)", cx + 6, cy + ldR - 4);
        }
      }

      // 1. Sun at center
      const sunGrad = ctx.createRadialGradient(cx, cy, 1, cx, cy, 18);
      sunGrad.addColorStop(0, "#fef3c7");
      sunGrad.addColorStop(0.35, "#f59e0b");
      sunGrad.addColorStop(1, "rgba(245, 158, 11, 0)");
      ctx.beginPath();
      ctx.arc(cx, cy, 18, 0, Math.PI * 2);
      ctx.fillStyle = sunGrad;
      ctx.fill();
      ctx.beginPath();
      ctx.arc(cx, cy, 5, 0, Math.PI * 2);
      ctx.fillStyle = "#fde68a";
      ctx.fill();

      // Track live Earth screen coords for JWST L2
      let earthLonRad = 0;

      // 2. Planets & Orbits
      for (const p of planets) {
        if (scaleMode === "inner" && p.semi_major_axis_au > 2.0) continue;

        const rPx = mapRadius(p.sun_distance_au, maxPx);
        // Subtle orbit ring
        ctx.beginPath();
        ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
        ctx.strokeStyle =
          p.id === selectedId ? "rgba(255, 255, 255, 0.24)" : "rgba(255, 255, 255, 0.08)";
        ctx.lineWidth = p.id === selectedId ? 1.2 : 0.85;
        ctx.stroke();

        // Advance angle accurately by mean motion 2*pi / period_days
        const baseRad = (Number(p.ecliptic_lon_deg || 0) * Math.PI) / 180;
        const omega = (2 * Math.PI) / Math.max(1, Number(p.period_days || 365.25));
        const lon = baseRad + omega * simDays;
        if (p.id === "earth") earthLonRad = lon;

        const px = cx + rPx * Math.cos(lon);
        const py = cy - rPx * Math.sin(lon);
        const rad = scaleMode === "inner" ? Number(p.radius_px || 4) + 1.2 : Number(p.radius_px || 4);

        if (p.id === selectedId) {
          ctx.beginPath();
          ctx.arc(px, py, rad + 5, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }

        // Saturn subtle ring
        if (p.id === "saturn") {
          ctx.beginPath();
          ctx.ellipse(px, py, rad * 1.9, rad * 0.65, -0.35, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(253, 230, 138, 0.55)";
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }

        ctx.beginPath();
        ctx.arc(px, py, rad, 0, Math.PI * 2);
        ctx.fillStyle = p.color || "#a1a1aa";
        ctx.fill();

        if (scaleMode === "inner" || p.semi_major_axis_au >= 1.0) {
          ctx.font = '500 10px "Geist Variable", ui-sans-serif, sans-serif';
          ctx.fillStyle = p.id === selectedId ? "#fafafa" : "#a1a1aa";
          ctx.fillText(p.name, px + rad + 5, py + 3);
        }

        hits.push({ id: p.id, x: px, y: py, r: Math.max(14, rad + 8) });
      }

      // 3. Parker Solar Probe eccentric ellipse (Inner view)
      const psp = spacecraft.find((s) => s.id === "parker-solar-probe");
      if (psp && scaleMode === "inner") {
        const a = Number(psp.semi_major_axis_au || 0.388);
        const e = Number(psp.eccentricity || 0.881);
        const rot = ((psp.perihelion_angle_deg || 30) * Math.PI) / 180;

        ctx.beginPath();
        for (let k = 0; k <= 80; k++) {
          const E = (k / 80) * Math.PI * 2;
          const xo = a * (Math.cos(E) - e);
          const yo = a * Math.sqrt(1 - e * e) * Math.sin(E);
          const xe = xo * Math.cos(rot) - yo * Math.sin(rot);
          const ye = xo * Math.sin(rot) + yo * Math.cos(rot);
          const sx = cx + mapRadius(Math.hypot(xe, ye), maxPx) * Math.cos(Math.atan2(ye, xe));
          const sy = cy - mapRadius(Math.hypot(xe, ye), maxPx) * Math.sin(Math.atan2(ye, xe));
          if (k === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.strokeStyle = "rgba(244, 63, 94, 0.35)";
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.setLineDash([]);

        // Solve PSP position along its 88-day orbit
        const baseLon = ((psp.ecliptic_lon_deg || 30) * Math.PI) / 180;
        const M = (baseLon - rot + (2 * Math.PI * simDays) / 88.0) % (2 * Math.PI);
        let E = M;
        for (let it = 0; it < 6; it++) E -= (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
        const xo = a * (Math.cos(E) - e);
        const yo = a * Math.sqrt(1 - e * e) * Math.sin(E);
        const xe = xo * Math.cos(rot) - yo * Math.sin(rot);
        const ye = xo * Math.sin(rot) + yo * Math.cos(rot);
        const px = cx + (xe / 1.85) * maxPx;
        const py = cy - (ye / 1.85) * maxPx;

        ctx.beginPath();
        ctx.arc(px, py, 3.4, 0, Math.PI * 2);
        ctx.fillStyle = "#f43f5e";
        ctx.fill();
        ctx.font = '500 10px "Geist Variable", ui-sans-serif, sans-serif';
        ctx.fillStyle = selectedId === "parker-solar-probe" ? "#fda4af" : "rgba(253, 164, 175, 0.8)";
        ctx.fillText("Parker", px + 7, py + 3);
        hits.push({ id: "parker-solar-probe", x: px, y: py, r: 15 });
      }

      // 4. JWST at Sun-Earth L2 (Inner view)
      const jwst = spacecraft.find((s) => s.id === "jwst");
      if (jwst && scaleMode === "inner") {
        const rJwst = mapRadius(1.09, maxPx); // slightly offset visually outside Earth so it's selectable
        const jx = cx + rJwst * Math.cos(earthLonRad);
        const jy = cy - rJwst * Math.sin(earthLonRad);
        ctx.beginPath();
        ctx.rect(jx - 3, jy - 3, 6, 6);
        ctx.fillStyle = "#f59e0b";
        ctx.fill();
        ctx.font = '500 10px "Geist Variable", ui-sans-serif, sans-serif';
        ctx.fillStyle = selectedId === "jwst" ? "#fde68a" : "rgba(253, 230, 138, 0.8)";
        ctx.fillText("JWST (L2)", jx + 7, jy + 3);
        hits.push({ id: "jwst", x: jx, y: jy, r: 15 });
      }

      // 5. Deep-space interstellar probes (Outer view: Voyager 1, Voyager 2, New Horizons)
      if (scaleMode === "outer") {
        for (const sc of spacecraft) {
          if (sc.id === "jwst" || sc.id === "parker-solar-probe") continue;
          const lon = ((sc.ecliptic_lon_deg || 0) * Math.PI) / 180;
          const speedAuPerDay = (Number(sc.orbital_speed_kms || 15) * 86400) / AU_KM;
          const rAu = Number(sc.sun_distance_au || 60) + speedAuPerDay * simDays;
          const rPx = mapRadius(rAu, maxPx);
          const sx = cx + rPx * Math.cos(lon);
          const sy = cy - rPx * Math.sin(lon);

          // Subtle radial trajectory ray from inner system outward
          const startR = mapRadius(12, maxPx);
          ctx.beginPath();
          ctx.moveTo(cx + startR * Math.cos(lon), cy - startR * Math.sin(lon));
          ctx.lineTo(sx, sy);
          ctx.strokeStyle =
            sc.id === selectedId ? "rgba(56, 189, 248, 0.55)" : "rgba(148, 163, 184, 0.25)";
          ctx.lineWidth = sc.id === selectedId ? 1.4 : 1;
          ctx.stroke();

          if (sc.id === selectedId) {
            ctx.beginPath();
            ctx.arc(sx, sy, 8, 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
            ctx.lineWidth = 1.2;
            ctx.stroke();
          }

          // Diamond probe marker
          ctx.save();
          ctx.translate(sx, sy);
          ctx.rotate(Math.PI / 4);
          ctx.fillStyle = sc.color || "#38bdf8";
          ctx.fillRect(-3.2, -3.2, 6.4, 6.4);
          ctx.restore();

          ctx.font = '600 10px "Geist Variable", ui-sans-serif, sans-serif';
          ctx.fillStyle = sc.id === selectedId ? "#fafafa" : "#e4e4e7";
          ctx.fillText(sc.name, sx + 9, sy + 3);

          hits.push({ id: sc.id, x: sx, y: sy, r: 16 });
        }
      }

      hitTargetsRef.current = hits;
      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [planets, spacecraft, scaleMode, selectedId]);

  const handleCanvasClick = (e) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    let best = null;
    for (const h of hitTargetsRef.current) {
      const d = Math.hypot(x - h.x, y - h.y);
      if (d <= h.r && (!best || d < best.d)) best = { id: h.id, d };
    }
    if (best) setSelectedId(best.id);
  };

  const baseMs = orreryData?.epoch_utc ? Date.parse(orreryData.epoch_utc) : mountMs;
  const simDateStr = new Date(baseMs + simDaysOffset * 86400 * 1000).toISOString().slice(0, 10);

  return (
    <section className="rounded-xl border border-white/8 bg-[#111114] overflow-hidden">
      {/* Header & Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/8 px-4 py-3">
        <div>
          <div className="flex items-center gap-1.5">
            <h3 className="text-sm font-medium text-zinc-100">
              Live Solar System Orrery
            </h3>
            <InfoTip
              title="Solar System Map"
              text="Shows real planet and spacecraft positions calculated from NASA/JPL orbital elements. Switch between Inner planets and Outer/Interstellar space, or click any object to inspect it."
            />
          </div>
          <p className="text-xs text-zinc-400">
            JPL Standish J2000 Keplerian ephemeris · Click any planet or spacecraft to inspect
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Scale Switch */}
          <div className="inline-flex rounded-lg border border-white/10 bg-zinc-950 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setScaleMode("inner")}
              className={`rounded-md px-2.5 py-1 font-medium transition ${
                scaleMode === "inner" ? "bg-zinc-800 text-zinc-50" : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              Inner System
            </button>
            <button
              type="button"
              onClick={() => setScaleMode("outer")}
              className={`rounded-md px-2.5 py-1 font-medium transition ${
                scaleMode === "outer" ? "bg-zinc-800 text-zinc-50" : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              Outer &amp; Interstellar
            </button>
          </div>

          {/* Time-Warp Buttons */}
          <div className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-zinc-950 p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => setIsPlaying((v) => !v)}
              aria-label={isPlaying ? "Pause time warp" : "Play time warp"}
              className="inline-flex h-6 w-6 items-center justify-center rounded-md text-zinc-300 hover:bg-zinc-800"
            >
              {isPlaying ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
            </button>
            {WARP_OPTIONS.map((w) => (
              <button
                key={w.label}
                type="button"
                onClick={() => {
                  setWarpDaysPerSec(w.daysPerSec);
                  setIsPlaying(w.daysPerSec > 0);
                }}
                className={`rounded-md px-2 py-0.5 font-mono transition ${
                  warpDaysPerSec === w.daysPerSec
                    ? "bg-zinc-800 text-zinc-50"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {w.label}
              </button>
            ))}
            <button
              type="button"
              onClick={() => {
                offsetRef.current = 0;
                setSimDaysOffset(0);
                setWarpDaysPerSec(0);
                setIsPlaying(false);
              }}
              aria-label="Reset date to today"
              className="inline-flex h-6 w-6 items-center justify-center rounded-md text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
            >
              <RotateCcw className="h-3 w-3" />
            </button>
          </div>
        </div>
      </div>

      {plainMode && (
        <div className="border-b border-white/8 bg-sky-500/[0.04] px-4 py-2 text-xs text-zinc-300">
          <strong className="font-medium text-sky-300">In plain English:</strong>{" "}
          {scaleMode === "inner"
            ? "You're looking down at the Sun and the 4 rocky inner planets. Notice how fast Mercury and NASA's Parker Solar Probe whip around the Sun compared to Earth."
            : "This zoomed-out log map shows all 8 planets plus Voyager 1 & 2 flying past the Heliopause — the edge of our Sun's magnetic bubble into interstellar space."}
        </div>
      )}

      {/* Interactive Canvas */}
      <div
        ref={containerRef}
        className="relative h-[340px] sm:h-[400px] w-full cursor-pointer bg-[#0a0b0e]"
      >
        <canvas ref={canvasRef} onClick={handleCanvasClick} className="block h-full w-full" />

        <div className="pointer-events-none absolute left-3 top-3 rounded-md border border-white/8 bg-zinc-950/80 px-2.5 py-1 font-mono text-[11px] text-zinc-300 tabular-nums backdrop-blur-sm">
          Date: {simDateStr} {simDaysOffset > 0 ? `(+${simDaysOffset}d)` : "(Today)"}
        </div>

        <div className="pointer-events-none absolute bottom-3 right-3 rounded-md border border-white/8 bg-zinc-950/80 px-2.5 py-1 text-[11px] text-zinc-400 backdrop-blur-sm">
          {scaleMode === "inner" ? "Linear scale · 0–1.85 AU" : "Log-radial scale · 0.3–185 AU"}
        </div>
      </div>

      {/* Selected Body Telemetry Inspector */}
      {selectedBody && (
        <div className="flex flex-col gap-3 border-t border-white/8 bg-[#0e0e11] px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span
                className="h-2.5 w-2.5 shrink-0 rounded-full"
                style={{ backgroundColor: selectedBody.color || "#38bdf8" }}
              />
              <span className="text-sm font-semibold text-zinc-100">{selectedBody.name}</span>
              <span className="rounded border border-white/10 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] uppercase text-zinc-400">
                {selectedBody.type}
              </span>
            </div>
            <p className="mt-1 text-xs text-zinc-400">{selectedBody.fact}</p>
          </div>

          <div className="flex shrink-0 flex-wrap gap-4 font-mono text-xs tabular-nums">
            <div>
              <div className="text-[10px] uppercase text-zinc-500">From Sun</div>
              <div className="text-zinc-100">{selectedBody.sun_distance_au} AU</div>
            </div>
            <div>
              <div className="text-[10px] uppercase text-zinc-500">From Earth</div>
              <div className="text-sky-300">{selectedBody.earth_distance_au} AU</div>
            </div>
            <div>
              <div className="text-[10px] uppercase text-zinc-500">Speed</div>
              <div className="text-zinc-200">{selectedBody.orbital_speed_kms} km/s</div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
