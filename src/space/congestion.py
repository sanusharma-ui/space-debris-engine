"""
NASA ODPO-Style LEO Orbital Congestion & Kessler Shell Analyzer + Orbital Decay Estimator.

Uses live CelesTrak bulk debris/station catalogs to compute:
  1. Altitude vs. Inclination scatter population (Gabbard / orbital shell distribution)
  2. 50 km LEO altitude-bin congestion density histogram (200 - 1,400 km)
  3. Physics-based orbital decay lifetime estimator driven by atmospheric density
     and live NOAA space weather thermospheric drag scaling.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from src.config.settings import GM, RE, atmospheric_density
from src.data.live_catalog import DEFAULT_SCAN_GROUPS, fetch_live_group

_RE_KM = RE / 1000.0

CONGESTION_ZONES: List[Dict[str, Any]] = [
    {
        "name": "Crewed LEO Station Zone (ISS / Tiangong)",
        "alt_min_km": 380,
        "alt_max_km": 440,
        "incl_range_deg": [40, 55],
    },
    {
        "name": "Cosmos 1408 ASAT Debris Belt",
        "alt_min_km": 440,
        "alt_max_km": 560,
        "incl_range_deg": [80, 85],
    },
    {
        "name": "Peak Kessler Density Shell (Fengyun-1C / Cosmos-2251 / Iridium-33)",
        "alt_min_km": 740,
        "alt_max_km": 900,
        "incl_range_deg": [72, 102],
    },
]


def estimate_orbital_lifetime(
    altitude_km: float,
    ballistic_coeff: float = 50.0,
    drag_density_scale: float = 1.0,
    reentry_alt_km: float = 120.0,
) -> Dict[str, Any]:
    """
    Physics-based circular-orbit decay lifetime estimator integrating
      da/dt = -rho(h) * v * a / B   (where B = m / (Cd * A) in kg/m^2)
    step-by-step from `altitude_km` down to `reentry_alt_km` (120 km).

    Uses the project's log-linear thermospheric density table scaled by live
    NOAA space weather (`drag_density_scale`).
    """
    h0 = float(altitude_km)
    B = max(1.0, min(5000.0, float(ballistic_coeff)))
    scale = max(0.25, min(6.0, float(drag_density_scale)))

    if h0 <= reentry_alt_km:
        return {
            "altitude_km": round(h0, 1),
            "ballistic_coeff_kg_m2": round(B, 1),
            "drag_density_scale": round(scale, 3),
            "lifetime_days": 0.0,
            "lifetime_years": 0.0,
            "lifetime_label": "Imminent Re-entry (< 1 day)",
            "initial_decay_m_per_day": None,
            "regime": "REENTRY",
        }

    # Integrate in altitude slabs of 2 km (exact for circular drag decay da/dt)
    dh_km = 2.0
    total_sec = 0.0
    h = h0
    cap_years = 500.0
    cap_sec = cap_years * 365.25 * 86400.0
    capped = False

    # Compute initial instantaneous decay rate at h0 (m/day)
    r0_m = RE + h0 * 1000.0
    v0 = math.sqrt(GM / r0_m)
    rho0 = atmospheric_density(h0 * 1000.0) * scale
    da_dt0 = (rho0 * v0 * r0_m) / B  # m/s
    initial_decay_m_per_day = da_dt0 * 86400.0

    while h > reentry_alt_km:
        step = min(dh_km, h - reentry_alt_km)
        h_mid = h - 0.5 * step
        rho = atmospheric_density(h_mid * 1000.0) * scale
        if rho <= 1e-18:
            capped = True
            total_sec = cap_sec
            break
        r_m = RE + h_mid * 1000.0
        v_ms = math.sqrt(GM / r_m)
        da_dt = (rho * v_ms * r_m) / B  # m/s
        dt_slab = (step * 1000.0) / max(da_dt, 1e-15)
        total_sec += dt_slab
        if total_sec >= cap_sec:
            capped = True
            total_sec = cap_sec
            break
        h -= step

    days = total_sec / 86400.0
    years = days / 365.25

    if capped:
        label = "> 500 years (effectively permanent)"
        regime = "LONG_LIVED_DEBRIS"
    elif years >= 25.0:
        label = f"~{years:.0f} years (exceeds 25-yr mitigation guideline)"
        regime = "LONG_LIVED_DEBRIS"
    elif years >= 1.5:
        label = f"~{years:.1f} years"
        regime = "MODERATE_DECAY"
    elif days >= 30.0:
        label = f"~{days / 30.4:.1f} months ({int(round(days))} days)"
        regime = "ACTIVE_DECAY"
    else:
        label = f"~{max(0.5, days):.1f} days"
        regime = "RAPID_DECAY"

    return {
        "altitude_km": round(h0, 1),
        "ballistic_coeff_kg_m2": round(B, 1),
        "drag_density_scale": round(scale, 3),
        "lifetime_days": round(days, 1),
        "lifetime_years": round(years, 2),
        "lifetime_label": label,
        "initial_decay_m_per_day": round(initial_decay_m_per_day, 2),
        "regime": regime,
        "capped": capped,
    }


def analyze_leo_congestion(
    groups: Optional[Sequence[str]] = None,
    force_refresh: bool = False,
    max_scatter_points: int = 450,
    allow_stale_fallback: bool = True,
) -> Dict[str, Any]:
    """
    Aggregate live CelesTrak debris & station groups into a NASA ODPO-style
    LEO orbital congestion snapshot:
      - Altitude vs. Inclination scatter points
      - 50 km LEO altitude-bin counts (200 - 1,400 km)
      - Per-cloud summary counts & peak congested shell
    """
    chosen = list(groups) if groups else list(DEFAULT_SCAN_GROUPS)
    now = datetime.now(timezone.utc)

    raw_records: List[Dict[str, Any]] = []
    group_counts: Dict[str, int] = {}
    failed_groups: List[Dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=min(5, max(1, len(chosen)))) as pool:
        futs = {
            pool.submit(
                fetch_live_group,
                g,
                force_refresh=force_refresh,
                allow_stale_fallback=allow_stale_fallback,
            ): g
            for g in chosen
        }
        for fut in as_completed(futs):
            g = futs[fut]
            try:
                recs, _ = fut.result()
                group_counts[g] = len(recs)
                raw_records.extend(recs)
            except Exception as exc:
                failed_groups.append({"group": g, "error": str(exc)})

    # Deduplicate by NORAD ID and filter to LEO (< 2,000 km mean altitude)
    dedup: Dict[int, Dict[str, Any]] = {}
    for r in raw_records:
        nid = int(r["norad_id"])
        if nid not in dedup:
            dedup[nid] = r

    leo_objects: List[Dict[str, Any]] = []
    for r in dedup.values():
        per = float(r.get("perigee_alt_km", 0.0))
        apo = float(r.get("apogee_alt_km", 0.0))
        mean_alt = 0.5 * (per + apo)
        if 140.0 <= mean_alt <= 2000.0:
            leo_objects.append(
                {
                    "norad_id": int(r["norad_id"]),
                    "name": r["name"],
                    "group": r.get("source_group", "unknown"),
                    "mean_alt_km": round(mean_alt, 1),
                    "perigee_alt_km": round(per, 1),
                    "apogee_alt_km": round(apo, 1),
                    "inclination_deg": round(float(r.get("inclination_deg", 0.0)), 2),
                    "eccentricity": round(float(r.get("eccentricity", 0.0)), 4),
                }
            )

    # 50 km altitude shell histogram from 200 to 1,400 km
    bin_edges = list(range(200, 1450, 50))
    shells: List[Dict[str, Any]] = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = [o for o in leo_objects if lo <= o["mean_alt_km"] < hi]
        by_grp: Dict[str, int] = {}
        for o in in_bin:
            by_grp[o["group"]] = by_grp.get(o["group"], 0) + 1
        shells.append(
            {
                "shell": f"{lo}-{hi}",
                "alt_min_km": lo,
                "alt_max_km": hi,
                "count": len(in_bin),
                "by_group": by_grp,
            }
        )

    peak_shell = max(shells, key=lambda s: s["count"]) if shells else None

    # Uniformly subsample scatter points per group so every cloud is represented clearly
    scatter: List[Dict[str, Any]] = []
    if len(leo_objects) <= max_scatter_points:
        scatter = leo_objects
    else:
        step = len(leo_objects) / float(max_scatter_points)
        scatter = [leo_objects[int(i * step)] for i in range(max_scatter_points)]

    return {
        "generated_at_utc": now.isoformat(),
        "total_catalog_objects": len(dedup),
        "total_leo_objects": len(leo_objects),
        "groups_loaded": group_counts,
        "failed_groups": failed_groups,
        "peak_shell": peak_shell,
        "altitude_shells": shells,
        "scatter_points": scatter,
        "notable_zones": CONGESTION_ZONES,
    }
