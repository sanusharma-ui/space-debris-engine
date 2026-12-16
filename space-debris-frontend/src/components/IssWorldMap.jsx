import React, { useMemo } from "react";
import { Moon, Sun } from "lucide-react";
import { InfoTip } from "./InfoTip";

/**
 * Clean minimal equirectangular continent outlines (lon, lat pairs) so the
 * ISS World Map renders crisp real-world geography with zero external map-tile bloat.
 */
const CONTINENTS = [
  // North America
  [[-168,66],[-162,60],[-140,60],[-125,49],[-124,40],[-117,32],[-105,20],[-90,15],[-83,9],[-79,9],[-83,15],[-87,21],[-97,26],[-90,30],[-81,25],[-80,32],[-75,36],[-70,42],[-65,45],[-60,47],[-66,51],[-56,52],[-64,60],[-78,63],[-95,69],[-128,70],[-156,71],[-166,68]],
  // Greenland
  [[-52,60],[-42,60],[-34,68],[-20,76],[-28,82],[-55,82],[-70,76],[-58,68]],
  // South America
  [[-80,9],[-74,11],[-62,10],[-50,1],[-35,-6],[-38,-14],[-42,-23],[-54,-35],[-65,-42],[-68,-54],[-74,-52],[-73,-40],[-71,-30],[-71,-18],[-81,-5]],
  // Europe
  [[-9,37],[-9,43],[-2,43],[-5,48],[2,51],[8,54],[6,59],[10,64],[20,70],[31,70],[40,66],[45,55],[40,46],[29,41],[24,38],[16,40],[12,44],[5,43],[0,39],[-5,36]],
  // UK & Ireland
  [[-6,50],[1,51],[1,53],[-3,58],[-6,57],[-5,53]],
  // Africa
  [[-17,15],[-12,28],[-6,36],[10,37],[15,32],[25,32],[33,31],[43,12],[51,11],[41,-2],[40,-15],[33,-26],[20,-35],[15,-28],[12,-15],[9,-1],[4,6],[-8,5],[-16,11]],
  // Madagascar
  [[44,-25],[47,-25],[50,-13],[48,-12],[44,-18]],
  // Asia + India + SE Asia
  [[27,41],[40,46],[45,55],[40,66],[60,70],[80,73],[110,74],[140,72],[170,66],[164,59],[155,52],[140,54],[135,44],[129,35],[122,31],[120,23],[109,20],[108,12],[103,1],[100,6],[98,16],[91,22],[87,22],[80,12],[77,8],[72,20],[67,25],[58,25],[50,29],[59,22],[52,15],[43,13],[35,28],[35,36]],
  // Japan
  [[130,31],[136,34],[141,38],[145,44],[141,44],[136,37],[130,33]],
  // Indonesia / Borneo / Sumatra
  [[95,5],[105,-6],[106,-7],[96,2]],
  [[109,1],[118,5],[116,-3],[110,-3]],
  // Australia
  [[114,-22],[122,-18],[131,-12],[136,-12],[142,-11],[146,-19],[153,-28],[150,-37],[140,-38],[131,-32],[122,-34],[115,-34],[113,-26]],
  // New Zealand
  [[167,-46],[174,-41],[178,-37],[174,-35],[170,-42]],
  // Antarctica
  [[-180,-72],[-120,-73],[-60,-65],[0,-70],[60,-68],[120,-67],[180,-72],[180,-89],[-180,-89]],
];

const W = 720;
const H = 340;

function project(lat, lon) {
  return {
    x: ((lon + 180) / 360) * W,
    y: ((90 - lat) / 180) * H,
  };
}

/**
 * Compute exact Solar Day/Night Terminator polygon path from Sub-Solar Point (lat_s, lon_s).
 */
function buildNightTerminatorPath(subSolar) {
  if (!subSolar) return { nightPath: "", curvePath: "" };
  const latS = Number(subSolar.latitude_deg || 0);
  const lonS = Number(subSolar.longitude_deg || 0);
  const latRad = (latS * Math.PI) / 180;
  // Clamp tan away from zero right on equinox
  const tanLat = Math.abs(Math.tan(latRad)) < 1e-4 ? (latRad >= 0 ? 1e-4 : -1e-4) : Math.tan(latRad);

  const pts = [];
  for (let lon = -180; lon <= 180; lon += 4) {
    const dLonRad = ((lon - lonS) * Math.PI) / 180;
    const termLat = (Math.atan(-Math.cos(dLonRad) / tanLat) * 180) / Math.PI;
    pts.push(project(termLat, lon));
  }

  const curvePath = pts
    .map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`)
    .join(" ");

  // Night pole is opposite to Sun's hemisphere: if Sun is North (+latS), South pole (y=H) is dark
  const nightPoleY = latS >= 0 ? H : 0;
  const nightPath = `${curvePath} L${W},${nightPoleY} L0,${nightPoleY} Z`;
  return { nightPath, curvePath };
}

export function IssWorldMap({ iss, plainMode = false }) {
  const track = useMemo(() => iss?.ground_track || [], [iss]);
  const geo = iss?.geodetic;
  const subSolar = iss?.sub_solar;

  const { nightPath, curvePath } = useMemo(
    () => buildNightTerminatorPath(subSolar),
    [subSolar],
  );

  // Split ground track cleanly across +/-180 deg antimeridian AND sunlit vs shadow segments
  const trackSegments = useMemo(() => {
    const segs = [];
    for (let i = 1; i < track.length; i++) {
      const prev = track[i - 1];
      const cur = track[i];
      if (Math.abs(cur.longitude_deg - prev.longitude_deg) > 180) continue;
      const p1 = project(prev.latitude_deg, prev.longitude_deg);
      const p2 = project(cur.latitude_deg, cur.longitude_deg);
      segs.push({ x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, sunlit: cur.sunlit !== false });
    }
    return segs;
  }, [track]);

  const nowPos = geo ? project(geo.latitude_deg, geo.longitude_deg) : null;
  const sunPos = subSolar ? project(subSolar.latitude_deg, subSolar.longitude_deg) : null;

  return (
    <div className="rounded-xl border border-white/8 bg-[#111114] overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/8 px-4 py-3">
        <div>
          <div className="flex items-center gap-1.5">
            <h3 className="text-sm font-medium text-zinc-100">
              ISS Live World Map · Real-Time Day/Night Terminator
            </h3>
            <InfoTip
              title="Day/Night Terminator"
              text="The curved shaded half of Earth shows where it is currently nighttime. Blue track means the ISS is in direct sunlight; indigo means it is flying through Earth's shadow."
            />
          </div>
          <p className="text-xs text-zinc-400">
            {iss
              ? `Next 92-minute SGP4 ground track · ${iss.sunlit ? "Currently in Orbital Daylight" : "Currently in Earth Shadow (Night)"}`
              : "Connect to backend to stream live ISS orbital ground track"}
          </p>
        </div>

        {geo && (
          <div className="flex flex-wrap items-center gap-2.5 font-mono text-xs tabular-nums">
            <span
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] ${
                iss?.sunlit
                  ? "border-amber-400/30 bg-amber-500/10 text-amber-200"
                  : "border-indigo-400/30 bg-indigo-500/10 text-indigo-200"
              }`}
            >
              {iss?.sunlit ? <Sun className="h-3 w-3" /> : <Moon className="h-3 w-3" />}
              {iss?.sunlit ? "Sunlit" : "Eclipse"}
            </span>
            <span className="text-zinc-300">
              {geo.latitude_deg >= 0 ? `${geo.latitude_deg.toFixed(2)}°N` : `${Math.abs(geo.latitude_deg).toFixed(2)}°S`},{" "}
              {geo.longitude_deg >= 0 ? `${geo.longitude_deg.toFixed(2)}°E` : `${Math.abs(geo.longitude_deg).toFixed(2)}°W`}
            </span>
            <span className="text-sky-300">{geo.altitude_km.toFixed(1)} km</span>
          </div>
        )}
      </div>

      {plainMode && (
        <div className="border-b border-white/8 bg-sky-500/[0.04] px-4 py-2 text-xs text-zinc-300">
          <strong className="font-medium text-sky-300">In plain English:</strong>{" "}
          The circle around the ISS shows the ~2,200 km area on Earth from which the station is above the horizon right now. The dark shaded half of the map is nighttime on Earth.
        </div>
      )}

      <div className="bg-[#090a0d] p-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full rounded-lg border border-white/8 bg-[#0c0e14]"
          role="img"
          aria-label="World map showing continents, real-time solar day and night terminator, and live ISS orbital ground track"
        >
          {/* Subtle Ocean Grid */}
          {[-60, -30, 0, 30, 60].map((lat) => {
            const y = ((90 - lat) / 180) * H;
            return (
              <line
                key={`lat-${lat}`}
                x1={0}
                y1={y}
                x2={W}
                y2={y}
                stroke={lat === 0 ? "rgba(255,255,255,0.11)" : "rgba(255,255,255,0.04)"}
                strokeWidth={lat === 0 ? 0.9 : 0.6}
              />
            );
          })}
          {[-120, -60, 0, 60, 120].map((lon) => {
            const x = ((lon + 180) / 360) * W;
            return (
              <line
                key={`lon-${lon}`}
                x1={x}
                y1={0}
                x2={x}
                y2={H}
                stroke="rgba(255,255,255,0.04)"
                strokeWidth={0.6}
              />
            );
          })}

          {/* World Continents */}
          <g fill="#1b1f29" stroke="#2f3646" strokeWidth="0.9" strokeLinejoin="round">
            {CONTINENTS.map((poly, idx) => (
              <polygon
                key={idx}
                points={poly
                  .map(([lon, lat]) => {
                    const p = project(lat, lon);
                    return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
                  })
                  .join(" ")}
              />
            ))}
          </g>

          {/* Real-Time Night Hemisphere Overlay + Solar Terminator */}
          {nightPath && (
            <>
              <path d={nightPath} fill="rgba(2, 4, 12, 0.56)" />
              <path
                d={curvePath}
                fill="none"
                stroke="rgba(251, 191, 36, 0.38)"
                strokeWidth="1.2"
                strokeDasharray="4 3"
              />
            </>
          )}

          {/* Live Sub-Solar Point (Sun directly overhead) */}
          {sunPos && (
            <g>
              <circle cx={sunPos.x} cy={sunPos.y} r="9" fill="rgba(251, 191, 36, 0.16)" />
              <circle cx={sunPos.x} cy={sunPos.y} r="3.5" fill="#fbbf24" />
            </g>
          )}

          {/* Propagated ISS Ground Track (Sky = Sunlit, Indigo = Eclipsed) */}
          {trackSegments.map((s, idx) => (
            <line
              key={idx}
              x1={s.x1}
              y1={s.y1}
              x2={s.x2}
              y2={s.y2}
              stroke={s.sunlit ? "#38bdf8" : "#818cf8"}
              strokeWidth="2"
              strokeLinecap="round"
            />
          ))}

          {/* Live ISS Marker & ~2,200 km Horizon Visibility Footprint */}
          {nowPos && (
            <g>
              <circle
                cx={nowPos.x}
                cy={nowPos.y}
                r="38"
                fill="rgba(56, 189, 248, 0.08)"
                stroke="rgba(56, 189, 248, 0.35)"
                strokeWidth="1"
              />
              <circle cx={nowPos.x} cy={nowPos.y} r="4.5" fill="#38bdf8" stroke="#fafafa" strokeWidth="1.5" />
              <text
                x={Math.min(W - 44, nowPos.x + 10)}
                y={Math.max(16, nowPos.y - 8)}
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

        <div className="mt-2 flex flex-wrap items-center justify-between gap-3 px-1 text-[11px] text-zinc-500">
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-sky-400" /> Sunlit Orbit
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-indigo-400" /> Earth Shadow
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-amber-400" /> Sub-Solar Sun
            </span>
          </div>
          {iss?.orbital_elements && (
            <span className="font-mono text-zinc-400 tabular-nums">
              {iss.orbital_elements.speed_kms?.toFixed(2)} km/s · {iss.orbital_elements.inclination_deg?.toFixed(1)}° incl · {iss.orbital_elements.period_min?.toFixed(1)} min orbit
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
