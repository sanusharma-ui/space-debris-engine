import React, { useState } from "react";
import { Crosshair } from "lucide-react";
import { formatDistance, formatProbability } from "../lib/api";

/**
 * NASA CARA / ESA-style 2D Encounter B-Plane Bullseye Diagram.
 *
 * Plots:
 *  - Satellite hard-body collision disk (R_c) centered at the origin (0, 0)
 *  - Nominal debris miss vector (mu_x, mu_y) with rotated 1-sigma, 2-sigma, 3-sigma
 *    combined covariance uncertainty ellipses
 *  - Post-avoidance-burn shifted miss vector (interactive across all RTN candidate burns)
 */
export function BPlaneBullseye({
  nominalBPlane,
  candidates = [],
  recommendedAxis = null,
  nominalMissM = null,
  debrisName = "Debris",
}) {
  const [selectedAxis, setSelectedAxis] = useState(recommendedAxis);
  const activeAxis =
    candidates.find((c) => c.axis === selectedAxis)?.axis ||
    recommendedAxis ||
    candidates[0]?.axis ||
    null;

  const activeCandidate = candidates.find((c) => c.axis === activeAxis) || null;
  const postBP = activeCandidate?.b_plane || null;

  if (!nominalBPlane) {
    return (
      <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-white/10 bg-[#111114]/70 p-6 text-center">
        <Crosshair className="h-5 w-5 text-zinc-600" />
        <p className="mt-2 text-xs font-medium text-zinc-300">B-Plane Encounter Bullseye</p>
        <p className="mt-1 max-w-xs text-[11px] text-zinc-500">
          Run a Live Scan or Avoidance Optimization to inspect the 2D covariance uncertainty ellipse and post-burn miss shift.
        </p>
      </div>
    );
  }

  const size = 280;
  const half = size / 2;
  const pad = 24;

  const nomX = Number(nominalBPlane.miss_x_m || 0);
  const nomY = Number(nominalBPlane.miss_y_m || 0);
  const sigMaj = Math.max(1, Number(nominalBPlane.sigma_major_m || 50));
  const sigMin = Math.max(1, Number(nominalBPlane.sigma_minor_m || 50));
  const angleDeg = Number(nominalBPlane.ellipse_angle_deg || 0);
  const rColl = Math.max(1, Number(nominalBPlane.collision_radius_m || 6));

  const postX = postBP ? Number(postBP.miss_x_m || 0) : null;
  const postY = postBP ? Number(postBP.miss_y_m || 0) : null;

  // Auto-scale viewport to cleanly fit origin, nominal 2.5-sigma ellipse, and post-burn point
  const maxExtent = Math.max(
    rColl * 4,
    Math.hypot(nomX, nomY) + sigMaj * 2.2,
    postX !== null && postY !== null ? Math.hypot(postX, postY) * 1.18 : 0,
    sigMaj * 3.0,
  );
  const scale = (half - pad) / Math.max(maxExtent, 10);

  const toX = (m) => half + m * scale;
  const toY = (m) => half - m * scale;

  const nomPxX = toX(nomX);
  const nomPxY = toY(nomY);
  const postPxX = postX !== null ? toX(postX) : null;
  const postPxY = postY !== null ? toY(postY) : null;
  const hbrPx = Math.max(3.5, rColl * scale);

  // Clean round range ring radius
  const ringMeters = Math.pow(10, Math.floor(Math.log10(maxExtent * 0.55)));
  const niceRingM =
    maxExtent * 0.55 / ringMeters >= 5
      ? ringMeters * 5
      : maxExtent * 0.55 / ringMeters >= 2
        ? ringMeters * 2
        : ringMeters;
  const ringPx = niceRingM * scale;

  return (
    <div className="flex flex-col rounded-xl border border-white/8 bg-[#111114] overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/8 px-4 py-3">
        <div>
          <h3 className="text-sm font-medium text-zinc-100">
            2D B-Plane Encounter Bullseye
          </h3>
          <p className="text-xs text-zinc-400">
            Satellite hard-body at origin · {debrisName} 1σ/2σ/3σ covariance ellipse
          </p>
        </div>
        <span className="font-mono text-[11px] text-zinc-400 tabular-nums">
          Mahalanobis {Number(nominalBPlane.mahalanobis_sigma || 0).toFixed(2)}σ
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 p-4 sm:grid-cols-12 sm:items-center">
        {/* Crisp B-Plane SVG */}
        <div className="flex justify-center sm:col-span-6">
          <svg
            viewBox={`0 0 ${size} ${size}`}
            className="h-[250px] w-[250px] rounded-lg border border-white/8 bg-[#0b0b0e]"
            role="img"
            aria-label="2D B-Plane encounter diagram showing satellite hard-body radius, nominal covariance ellipses, and post-maneuver miss point"
          >
            {/* Reference axes */}
            <line x1={0} y1={half} x2={size} y2={half} stroke="rgba(255,255,255,0.08)" strokeWidth="1" />
            <line x1={half} y1={0} x2={half} y2={size} stroke="rgba(255,255,255,0.08)" strokeWidth="1" />

            {/* Reference distance ring */}
            {ringPx > 14 && ringPx < half - 8 && (
              <g>
                <circle
                  cx={half}
                  cy={half}
                  r={ringPx}
                  fill="none"
                  stroke="rgba(255,255,255,0.07)"
                  strokeDasharray="3 3"
                  strokeWidth="1"
                />
                <text
                  x={half + ringPx + 3}
                  y={half - 4}
                  fill="#71717a"
                  fontSize="9"
                  fontFamily="monospace"
                >
                  {formatDistance(niceRingM)}
                </text>
              </g>
            )}

            {/* 3-sigma, 2-sigma, 1-sigma covariance ellipses centered on nominal miss */}
            <g transform={`translate(${nomPxX} ${nomPxY}) rotate(${-angleDeg})`}>
              <ellipse
                cx={0}
                cy={0}
                rx={Math.max(2, sigMaj * 3 * scale)}
                ry={Math.max(2, sigMin * 3 * scale)}
                fill="rgba(245, 158, 11, 0.03)"
                stroke="rgba(245, 158, 11, 0.22)"
                strokeDasharray="2 3"
                strokeWidth="1"
              />
              <ellipse
                cx={0}
                cy={0}
                rx={Math.max(2, sigMaj * 2 * scale)}
                ry={Math.max(2, sigMin * 2 * scale)}
                fill="rgba(245, 158, 11, 0.05)"
                stroke="rgba(245, 158, 11, 0.42)"
                strokeDasharray="4 3"
                strokeWidth="1"
              />
              <ellipse
                cx={0}
                cy={0}
                rx={Math.max(2, sigMaj * scale)}
                ry={Math.max(2, sigMin * scale)}
                fill="rgba(245, 158, 11, 0.1)"
                stroke="rgba(245, 158, 11, 0.78)"
                strokeWidth="1.25"
              />
            </g>

            {/* Satellite hard-body disk at origin */}
            <circle
              cx={half}
              cy={half}
              r={hbrPx}
              fill="rgba(56, 189, 248, 0.25)"
              stroke="#38bdf8"
              strokeWidth="1.4"
            />
            <circle cx={half} cy={half} r="1.8" fill="#e0f2fe" />

            {/* Shift vector from nominal miss -> post-burn miss */}
            {postPxX !== null && postPxY !== null && (
              <g>
                <line
                  x1={nomPxX}
                  y1={nomPxY}
                  x2={postPxX}
                  y2={postPxY}
                  stroke="#34d399"
                  strokeDasharray="4 2"
                  strokeWidth="1.5"
                />
                <circle cx={postPxX} cy={postPxY} r="4.5" fill="#10b981" stroke="#ecfdf5" strokeWidth="1.2" />
              </g>
            )}

            {/* Nominal miss point */}
            <circle cx={nomPxX} cy={nomPxY} r="3.8" fill="#f59e0b" stroke="#09090b" strokeWidth="1" />

            {/* Axis captions */}
            <text x={size - 26} y={half - 5} fill="#71717a" fontSize="9" fontFamily="monospace">
              +ξ
            </text>
            <text x={half + 5} y={13} fill="#71717a" fontSize="9" fontFamily="monospace">
              +ζ
            </text>
          </svg>
        </div>

        {/* Interactive Metrics & Burn Axis Switcher */}
        <div className="space-y-3 sm:col-span-6">
          <div className="grid grid-cols-2 gap-2 font-mono text-xs tabular-nums">
            <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-2.5">
              <div className="text-[10px] uppercase text-zinc-500">1σ Ellipse Axes</div>
              <div className="mt-0.5 text-zinc-100">
                {formatDistance(sigMaj)} × {formatDistance(sigMin)}
              </div>
            </div>
            <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-2.5">
              <div className="text-[10px] uppercase text-zinc-500">Hard-Body Rc</div>
              <div className="mt-0.5 text-sky-300">{rColl.toFixed(1)} m</div>
            </div>
            <div className="rounded-lg border border-white/8 bg-zinc-950/75 p-2.5">
              <div className="text-[10px] uppercase text-zinc-500">Nominal Miss</div>
              <div className="mt-0.5 text-amber-300">
                {formatDistance(nominalMissM ?? nominalBPlane.miss_2d_m)}
              </div>
            </div>
            <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/[0.06] p-2.5">
              <div className="text-[10px] uppercase text-emerald-300/80">
                {activeCandidate ? activeCandidate.axis : "Post-Burn"}
              </div>
              <div className="mt-0.5 text-emerald-300">
                {activeCandidate ? formatDistance(activeCandidate.miss_distance_m) : "—"}
              </div>
            </div>
          </div>

          {activeCandidate && (
            <div className="rounded-lg border border-white/8 bg-zinc-950/60 px-3 py-2 text-[11px] text-zinc-400 font-mono tabular-nums">
              {activeCandidate.label}:{" "}
              <span className={activeCandidate.miss_gain_m >= 0 ? "text-emerald-400" : "text-rose-400"}>
                {activeCandidate.miss_gain_m >= 0 ? "+" : ""}
                {formatDistance(activeCandidate.miss_gain_m)}
              </span>{" "}
              · Pc {formatProbability(activeCandidate.collision_probability)}
            </div>
          )}

          {candidates.length > 0 && (
            <div>
              <div className="mb-1.5 text-[10px] font-medium uppercase tracking-wider text-zinc-500">
                Preview Burn Shift in B-Plane
              </div>
              <div className="flex flex-wrap gap-1.5">
                {candidates.map((c) => {
                  const isAct = c.axis === activeAxis;
                  return (
                    <button
                      key={c.axis}
                      type="button"
                      onClick={() => setSelectedAxis(c.axis)}
                      className={`rounded-md border px-2 py-1 font-mono text-[11px] transition ${
                        isAct
                          ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-200"
                          : "border-white/8 bg-zinc-900 text-zinc-400 hover:border-white/15 hover:text-zinc-200"
                      }`}
                    >
                      {c.axis}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Legend */}
          <div className="flex flex-wrap items-center gap-3 pt-1 text-[11px] text-zinc-500">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-sky-400" /> Sat HBR
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-amber-400" /> Nominal + 1–3σ
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-emerald-400" /> Post-Burn
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
