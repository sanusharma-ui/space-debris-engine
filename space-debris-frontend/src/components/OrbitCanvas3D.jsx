import React, { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";

const RE_M = 6378137.0;

function rotatePoint(p, yaw, pitch) {
  // ECI (x, y, z with z = North Pole) -> screen 3D (x right, y up, z toward viewer)
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);

  // Rotate around Z (yaw)
  const x1 = p[0] * cy - p[1] * sy;
  const y1 = p[0] * sy + p[1] * cy;
  const z1 = p[2];

  // Tilt by pitch (around screen X) so Z-north tilts nicely
  const sx = x1;
  const syScreen = z1 * cp + y1 * sp;
  const sz = -z1 * sp + y1 * cp;
  return [sx, syScreen, sz];
}

function projectPoint(rot, cx, cy, scale, camDist = 5.4) {
  const persp = camDist / Math.max(0.8, camDist - rot[2]);
  return {
    x: cx + rot[0] * scale * persp,
    y: cy - rot[1] * scale * persp,
    z: rot[2],
    persp,
  };
}

function debrisStrokeColor(level, isSelected) {
  if (isSelected) return "#f8fafc";
  switch (String(level || "").toUpperCase()) {
    case "CRITICAL":
      return "rgba(244, 63, 94, 0.85)";
    case "WARNING":
      return "rgba(245, 158, 11, 0.8)";
    case "WATCH":
      return "rgba(56, 189, 248, 0.45)";
    default:
      return "rgba(161, 161, 170, 0.3)";
  }
}

export function OrbitCanvas3D({
  trajectories,
  targetName = "ISS (ZARYA)",
  selectedDebrisId = null,
  lookaheadSec = 5400,
}) {
  const containerRef = useRef(null);
  const canvasRef = useRef(null);

  const [isPlaying, setIsPlaying] = useState(true);
  const [progress, setProgress] = useState(0);
  const [zoom, setZoom] = useState(1.0);

  const cameraRef = useRef({
    yaw: 0.65,
    pitch: 0.38,
    dragging: false,
    lastX: 0,
    lastY: 0,
  });
  const progressRef = useRef(0);
  const playingRef = useRef(true);
  const zoomRef = useRef(1.0);

  useEffect(() => {
    playingRef.current = isPlaying;
  }, [isPlaying]);

  useEffect(() => {
    zoomRef.current = zoom;
  }, [zoom]);

  useEffect(() => {
    progressRef.current = progress;
  }, [progress]);

  const satPtsRaw = useMemo(() => trajectories?.satellite || [], [trajectories]);
  const debTracks = useMemo(() => trajectories?.debris || [], [trajectories]);
  const hasRealData = satPtsRaw.length > 1;

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;

    let width = container.clientWidth || 640;
    let height = container.clientHeight || 380;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    const resize = () => {
      width = container.clientWidth || 640;
      height = container.clientHeight || 380;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    };
    resize();

    const ro = new ResizeObserver(resize);
    ro.observe(container);

    // Pre-normalize ECI coordinates to Earth radii (RE = 1.0)
    const satNorm = satPtsRaw.map((p) => [p[0] / RE_M, p[1] / RE_M, p[2] / RE_M]);
    const debNorm = debTracks.map((tr) => ({
      ...tr,
      pts: (tr.points_eci_m || []).map((p) => [p[0] / RE_M, p[1] / RE_M, p[2] / RE_M]),
    }));

    // Fallback reference orbit (51.6 deg ISS inclination) shown before first live scan
    const idleRing = Array.from({ length: 96 }, (_, i) => {
      const th = (i / 95) * Math.PI * 2;
      const r = 1.066;
      const inc = (51.64 * Math.PI) / 180;
      return [r * Math.cos(th), r * Math.sin(th) * Math.cos(inc), r * Math.sin(th) * Math.sin(inc)];
    });

    let rafId = 0;
    let lastTs = performance.now();

    const drawOrbitPath = (ctx, pts, cx, cy, scale, yaw, pitch, color, lineWidth, behindOnly) => {
      if (pts.length < 2) return;
      ctx.beginPath();
      let drawing = false;
      for (let i = 0; i < pts.length; i++) {
        const rot = rotatePoint(pts[i], yaw, pitch);
        const proj = projectPoint(rot, cx, cy, scale);
        const isBehind = rot[2] < 0;
        if (isBehind !== behindOnly) {
          drawing = false;
          continue;
        }
        if (!drawing) {
          ctx.moveTo(proj.x, proj.y);
          drawing = true;
        } else {
          ctx.lineTo(proj.x, proj.y);
        }
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    };

    const render = (now) => {
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;

      if (!cameraRef.current.dragging && !reducedMotion) {
        cameraRef.current.yaw += dt * 0.08;
      }

      if (playingRef.current && hasRealData && !reducedMotion) {
        progressRef.current = (progressRef.current + dt * 0.045) % 1;
        setProgress(progressRef.current);
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const cx = width * 0.5;
      const cy = height * 0.5;
      const baseScale = Math.min(width, height) * 0.34 * zoomRef.current;
      const { yaw, pitch } = cameraRef.current;

      // 1. Back-hemisphere orbits (behind Earth)
      if (hasRealData) {
        for (const tr of debNorm) {
          const sel = selectedDebrisId && tr.debris_id === selectedDebrisId;
          drawOrbitPath(
            ctx,
            tr.pts,
            cx,
            cy,
            baseScale,
            yaw,
            pitch,
            debrisStrokeColor(tr.threat_level, sel),
            sel ? 1.8 : 1.0,
            true,
          );
        }
        drawOrbitPath(ctx, satNorm, cx, cy, baseScale, yaw, pitch, "rgba(56, 189, 248, 0.35)", 1.6, true);
      } else {
        drawOrbitPath(ctx, idleRing, cx, cy, baseScale, yaw, pitch, "rgba(56, 189, 248, 0.22)", 1.25, true);
      }

      // 2. Minimal dark Earth sphere with subtle terminator shading
      const earthRadiusPx = baseScale * 1.0;
      const grad = ctx.createRadialGradient(
        cx - earthRadiusPx * 0.32,
        cy - earthRadiusPx * 0.28,
        earthRadiusPx * 0.08,
        cx,
        cy,
        earthRadiusPx,
      );
      grad.addColorStop(0, "#242730");
      grad.addColorStop(0.55, "#14161c");
      grad.addColorStop(1, "#0a0b0e");

      ctx.beginPath();
      ctx.arc(cx, cy, earthRadiusPx, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();

      // Subtle latitude & longitude graticule on front hemisphere only
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, earthRadiusPx, 0, Math.PI * 2);
      ctx.clip();

      ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
      ctx.lineWidth = 0.8;

      // Parallels (-60, -30, 0, +30, +60)
      for (const latDeg of [-60, -30, 0, 30, 60]) {
        const lat = (latDeg * Math.PI) / 180;
        const rLat = Math.cos(lat);
        const zLat = Math.sin(lat);
        ctx.beginPath();
        let started = false;
        for (let a = 0; a <= 72; a++) {
          const lon = (a / 72) * Math.PI * 2;
          const rot = rotatePoint([rLat * Math.cos(lon), rLat * Math.sin(lon), zLat], yaw, pitch);
          if (rot[2] < -0.02) {
            started = false;
            continue;
          }
          const proj = projectPoint(rot, cx, cy, baseScale);
          if (!started) {
            ctx.moveTo(proj.x, proj.y);
            started = true;
          } else {
            ctx.lineTo(proj.x, proj.y);
          }
        }
        ctx.strokeStyle = latDeg === 0 ? "rgba(255, 255, 255, 0.11)" : "rgba(255, 255, 255, 0.055)";
        ctx.stroke();
      }

      // Meridians every 30 deg
      for (let lonDeg = 0; lonDeg < 360; lonDeg += 30) {
        const lon = (lonDeg * Math.PI) / 180;
        ctx.beginPath();
        let started = false;
        for (let b = -90; b <= 90; b += 6) {
          const lat = (b * Math.PI) / 180;
          const rot = rotatePoint(
            [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)],
            yaw,
            pitch,
          );
          if (rot[2] < -0.02) {
            started = false;
            continue;
          }
          const proj = projectPoint(rot, cx, cy, baseScale);
          if (!started) {
            ctx.moveTo(proj.x, proj.y);
            started = true;
          } else {
            ctx.lineTo(proj.x, proj.y);
          }
        }
        ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
        ctx.stroke();
      }
      ctx.restore();

      // Subtle atmospheric rim
      ctx.beginPath();
      ctx.arc(cx, cy, earthRadiusPx, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.24)";
      ctx.lineWidth = 1.1;
      ctx.stroke();

      // 3. Front-hemisphere orbits (in front of Earth)
      if (hasRealData) {
        for (const tr of debNorm) {
          const sel = selectedDebrisId && tr.debris_id === selectedDebrisId;
          drawOrbitPath(
            ctx,
            tr.pts,
            cx,
            cy,
            baseScale,
            yaw,
            pitch,
            debrisStrokeColor(tr.threat_level, sel),
            sel ? 2.1 : 1.1,
            false,
          );
        }
        drawOrbitPath(ctx, satNorm, cx, cy, baseScale, yaw, pitch, "#38bdf8", 2.0, false);

        // 4. Animated spacecraft & debris markers at scrubbed timeline index
        const satIdx = Math.min(satNorm.length - 1, Math.floor(progressRef.current * (satNorm.length - 1)));
        const satRot = rotatePoint(satNorm[satIdx], yaw, pitch);
        const satProj = projectPoint(satRot, cx, cy, baseScale);

        // Draw debris markers
        for (const tr of debNorm) {
          if (!tr.pts.length) continue;
          const dIdx = Math.min(tr.pts.length - 1, Math.floor(progressRef.current * (tr.pts.length - 1)));
          const dRot = rotatePoint(tr.pts[dIdx], yaw, pitch);
          if (dRot[2] < 0) continue; // occluded by Earth
          const dProj = projectPoint(dRot, cx, cy, baseScale);
          const sel = selectedDebrisId && tr.debris_id === selectedDebrisId;

          ctx.beginPath();
          ctx.arc(dProj.x, dProj.y, sel ? 4.2 : 2.6, 0, Math.PI * 2);
          ctx.fillStyle = sel
            ? "#fafafa"
            : tr.threat_level === "CRITICAL"
              ? "#f43f5e"
              : tr.threat_level === "WARNING"
                ? "#f59e0b"
                : "#a1a1aa";
          ctx.fill();

          if (sel) {
            ctx.font = '500 11px "Geist Variable", ui-sans-serif, sans-serif';
            ctx.fillStyle = "#f4f4f5";
            ctx.fillText(tr.debris_id, dProj.x + 8, dProj.y + 4);
          }
        }

        // Target satellite marker (always visible when in front, dimmed when behind)
        ctx.beginPath();
        ctx.arc(satProj.x, satProj.y, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = satRot[2] >= 0 ? "#38bdf8" : "rgba(56, 189, 248, 0.4)";
        ctx.fill();
        if (satRot[2] >= 0) {
          ctx.beginPath();
          ctx.arc(satProj.x, satProj.y, 9, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
          ctx.lineWidth = 1.2;
          ctx.stroke();

          ctx.font = '600 11px "Geist Variable", ui-sans-serif, sans-serif';
          ctx.fillStyle = "#e0f2fe";
          ctx.fillText(targetName, satProj.x + 11, satProj.y + 4);
        }
      } else {
        drawOrbitPath(ctx, idleRing, cx, cy, baseScale, yaw, pitch, "rgba(56, 189, 248, 0.55)", 1.5, false);
      }

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [satPtsRaw, debTracks, hasRealData, selectedDebrisId, targetName]);

  const handlePointerDown = (e) => {
    cameraRef.current.dragging = true;
    cameraRef.current.lastX = e.clientX;
    cameraRef.current.lastY = e.clientY;
    e.currentTarget.setPointerCapture?.(e.pointerId);
  };

  const handlePointerMove = (e) => {
    if (!cameraRef.current.dragging) return;
    const dx = e.clientX - cameraRef.current.lastX;
    const dy = e.clientY - cameraRef.current.lastY;
    cameraRef.current.lastX = e.clientX;
    cameraRef.current.lastY = e.clientY;
    cameraRef.current.yaw += dx * 0.008;
    cameraRef.current.pitch = Math.max(-1.35, Math.min(1.35, cameraRef.current.pitch + dy * 0.008));
  };

  const handlePointerUp = () => {
    cameraRef.current.dragging = false;
  };

  const resetView = () => {
    cameraRef.current.yaw = 0.65;
    cameraRef.current.pitch = 0.38;
    setZoom(1.0);
  };

  const scrubbedSec = Math.round(progress * lookaheadSec);
  const scrubbedMin = Math.floor(scrubbedSec / 60);

  return (
    <div className="flex flex-col rounded-xl border border-white/8 bg-[#111114] overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/8 px-4 py-3">
        <div>
          <h3 className="text-sm font-medium text-zinc-100">
            Propagated 3D Orbital Geometry
          </h3>
          <p className="text-xs text-zinc-400">
            {hasRealData
              ? `Real TEME trajectories · ${debTracks.length} closest tracked objects · Drag to rotate`
              : "Awaiting live scan · Drag to inspect Earth reference frame"}
          </p>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.65, Number((z - 0.15).toFixed(2))))}
            aria-label="Zoom out"
            className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-white/10 bg-zinc-900 text-zinc-300 transition hover:bg-zinc-800 hover:text-white"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(2.2, Number((z + 0.15).toFixed(2))))}
            aria-label="Zoom in"
            className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-white/10 bg-zinc-900 text-zinc-300 transition hover:bg-zinc-800 hover:text-white"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={resetView}
            aria-label="Reset camera view"
            className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-white/10 bg-zinc-900 text-zinc-300 transition hover:bg-zinc-800 hover:text-white"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div
        ref={containerRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        className="relative h-[320px] sm:h-[380px] w-full cursor-grab active:cursor-grabbing select-none bg-[#0b0b0e]"
      >
        <canvas ref={canvasRef} className="block h-full w-full" />

        {/* Subtle minimalist legend */}
        <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap items-center gap-3 rounded-md border border-white/8 bg-zinc-950/80 px-2.5 py-1.5 text-[11px] text-zinc-300 backdrop-blur-sm">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-sky-400" />
            {targetName}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-zinc-400" />
            Nominal Debris
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-400" />
            Warning
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-rose-500" />
            Critical
          </span>
        </div>

        {!hasRealData && (
          <div className="pointer-events-none absolute inset-x-4 bottom-4 flex justify-center">
            <div className="rounded-md border border-white/10 bg-zinc-950/85 px-3 py-1.5 text-xs text-zinc-400 backdrop-blur-sm">
              Click <span className="font-medium text-zinc-100">Run Live Scan</span> to plot live SGP4 orbital paths
            </div>
          </div>
        )}
      </div>

      {/* Timeline scrubber */}
      {hasRealData && (
        <div className="flex items-center gap-3 border-t border-white/8 bg-[#0e0e11] px-4 py-2.5">
          <button
            type="button"
            onClick={() => setIsPlaying((p) => !p)}
            aria-label={isPlaying ? "Pause orbit playback" : "Play orbit playback"}
            className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-white/10 bg-zinc-900 text-zinc-200 transition hover:bg-zinc-800"
          >
            {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          </button>

          <input
            type="range"
            min={0}
            max={1000}
            value={Math.round(progress * 1000)}
            onChange={(e) => {
              setIsPlaying(false);
              const val = Number(e.target.value) / 1000;
              progressRef.current = val;
              setProgress(val);
            }}
            aria-label="Orbital timeline scrubber"
            className="h-1.5 flex-1 cursor-pointer rounded-full bg-zinc-800"
          />

          <span className="w-20 text-right font-mono text-xs text-zinc-400 tabular-nums">
            T+{scrubbedMin}m {String(scrubbedSec % 60).padStart(2, "0")}s
          </span>
        </div>
      )}
    </div>
  );
}
