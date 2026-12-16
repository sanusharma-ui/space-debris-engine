from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
import time
import numpy as np

from src.config import settings
from src.config.settings import clamp_lookahead
from src.engine.engine1 import Engine1
from src.engine.engine2 import Engine2
from src.engine.risk_filter import shortlist
from src.physics.avoidance import compute_burn_trade_space, optimize_avoidance_maneuver
from src.physics.entity import Entity
from src.propagation.sgp4_propagator import (
    orbital_elements_from_state,
    satrec_from_tle,
    teme_to_geodetic,
)
from src.simulation.runner import run_simulation


def _vec3_to_np(v: Any) -> np.ndarray:
    if v is None:
        raise ValueError("Missing vector")
    if isinstance(v, dict) and {"x", "y", "z"} <= set(v.keys()):
        return np.array([v["x"], v["y"], v["z"]], dtype=float)
    arr = np.array(v, dtype=float)
    if arr.shape == (3,):
        return arr
    if arr.shape == (2,):
        return np.array([arr[0], arr[1], 0.0], dtype=float)
    raise ValueError(f"Invalid vector: {v!r}")


def _as_entity(obj: Any) -> Entity:
    if isinstance(obj, Entity):
        return obj
    bc = float(getattr(obj, "ballistic_coeff", getattr(settings, "DEFAULT_BALLISTIC_COEFF", 50.0)))
    ent = Entity(
        position=getattr(obj, "position"),
        velocity=getattr(obj, "velocity"),
        ballistic_coeff=bc,
        cov_pos=getattr(obj, "cov_pos", None),
        cov_vel=getattr(obj, "cov_vel", None),
    )
    for attr in ("name", "norad_id", "epoch_utc", "frame", "tle1", "tle2", "satrec", "source_group"):
        if hasattr(obj, attr):
            setattr(ent, attr, getattr(obj, attr))
    return ent


def _threat_level(miss_distance: Optional[float], probability: Optional[float]) -> str:
    md = float(miss_distance) if (miss_distance is not None and np.isfinite(miss_distance)) else float("inf")
    pc = float(probability) if (probability is not None and np.isfinite(probability)) else 0.0

    if md <= float(getattr(settings, "DANGER_RADIUS", 1000.0)) or pc >= 1e-3:
        return "CRITICAL"
    if md <= float(getattr(settings, "CONFIRM_ESCALATION_THRESHOLD", 5000.0)) or pc >= 1e-4:
        return "WARNING"
    if md <= float(getattr(settings, "SCREENING_ESCALATION_THRESHOLD", 10000.0)) or pc >= 1e-6:
        return "WATCH"
    return "NOMINAL"


def _downsample_track(points: Sequence[Any], max_points: int = 120) -> List[List[float]]:
    if not points:
        return []
    n = len(points)
    if n <= max_points:
        return [[float(p[0]), float(p[1]), float(p[2])] for p in points]
    indices = np.linspace(0, n - 1, max_points, dtype=int)
    return [[float(points[i][0]), float(points[i][1]), float(points[i][2])] for i in indices]


def _build_entities_from_manual(payload: Dict[str, Any]) -> Tuple[Entity, List[Entity]]:
    sat_pos = _vec3_to_np(payload.get("sat_pos"))
    sat_vel = _vec3_to_np(payload.get("sat_vel"))

    sat = Entity(
        position=sat_pos,
        velocity=sat_vel,
        ballistic_coeff=float(payload.get("sat_ballistic_coeff", getattr(settings, "DEFAULT_BALLISTIC_COEFF", 50.0))),
        cov_pos=payload.get("sat_cov_pos", None),
        cov_vel=payload.get("sat_cov_vel", None),
    )
    setattr(sat, "name", payload.get("sat_name", "SAT"))

    debris_states = payload.get("debris_states") or []
    debris_list: List[Entity] = []

    for i, d in enumerate(debris_states):
        pos = _vec3_to_np(d.get("pos") or d.get("position"))
        vel = _vec3_to_np(d.get("vel") or d.get("velocity"))
        bc = float(d.get("ballistic_coeff", getattr(settings, "DEFAULT_BALLISTIC_COEFF", 50.0)))

        ent = Entity(
            position=pos,
            velocity=vel,
            ballistic_coeff=bc,
            cov_pos=d.get("cov_pos", None),
            cov_vel=d.get("cov_vel", None),
        )
        setattr(ent, "name", d.get("name", f"DEB-{i+1}"))
        debris_list.append(ent)

    return sat, debris_list


def _build_entities_from_tle(payload: Dict[str, Any]) -> Tuple[Any, List[Any]]:
    from src.data.tle_to_state import tle_to_state
    from src.data.tle_entity_factory import entity_from_tle

    sat_tle = payload.get("satellite_tle")
    deb_tles = payload.get("debris_tles") or []

    if not sat_tle or not sat_tle.get("tle1") or not sat_tle.get("tle2"):
        raise ValueError("satellite_tle with tle1/tle2 required for TLE mode")

    epoch0 = payload.get("epoch_utc")
    if epoch0 is None:
        epoch0 = datetime.now(timezone.utc)
    else:
        if isinstance(epoch0, str):
            epoch0 = datetime.fromisoformat(epoch0)
        if epoch0.tzinfo is None:
            epoch0 = epoch0.replace(tzinfo=timezone.utc)

    r_s, v_s = tle_to_state(sat_tle["tle1"], sat_tle["tle2"], epoch=epoch0)
    satellite = entity_from_tle(r_s, v_s, tle1=sat_tle["tle1"], tle2=sat_tle["tle2"], epoch_utc=epoch0)

    satellite.name = sat_tle.get("name", "SAT")
    satellite.norad_id = sat_tle.get("norad_id")
    satellite.source_group = sat_tle.get("source_group")
    satellite.satrec = satrec_from_tle(sat_tle["tle1"], sat_tle["tle2"])
    satellite.frame = "TEME"

    debris_list: List[Any] = []
    for i, d in enumerate(deb_tles):
        if not d.get("tle1") or not d.get("tle2"):
            continue
        try:
            r_d, v_d = tle_to_state(d["tle1"], d["tle2"], epoch=epoch0)
        except Exception:
            continue
        debris = entity_from_tle(r_d, v_d, tle1=d["tle1"], tle2=d["tle2"], epoch_utc=epoch0)

        debris.name = d.get("name", f"DEB-{i+1}")
        debris.norad_id = d.get("norad_id")
        debris.source_group = d.get("source_group")
        debris.tle_age_hours = d.get("tle_age_hours")
        debris.satrec = satrec_from_tle(d["tle1"], d["tle2"])
        debris.frame = "TEME"
        debris_list.append(debris)

    return satellite, debris_list


def _compute_summary(screening: List[Dict[str, Any]]) -> Dict[str, Any]:
    risk_thr = float(getattr(settings, "SCREENING_RISK_THRESHOLD", getattr(settings, "RISK_THRESHOLD", 1e-6)))
    esc_thr = float(getattr(settings, "SCREENING_ESCALATION_THRESHOLD", getattr(settings, "ESCALATION_THRESHOLD", 5000.0)))

    min_miss = float("inf")
    max_prob = 0.0
    max_risk = 0.0
    high_ids = set()

    for r in screening or []:
        if r.get("inside_horizon") is False:
            continue

        md = r.get("miss_distance", r.get("distance", None))
        if md is not None:
            try:
                min_miss = min(min_miss, float(md))
            except Exception:
                pass

        p = r.get("probability", r.get("prob", r.get("risk", 0.0)))
        try:
            p = float(p)
        except Exception:
            p = 0.0

        max_prob = max(max_prob, p)
        max_risk = max(max_risk, float(r.get("risk", p) or p))

        if r.get("is_high_risk"):
            did = r.get("debris_id") or r.get("name")
            if did:
                high_ids.add(str(did))

    escalate = (min_miss < esc_thr) or (max_prob > risk_thr)
    finite_min = float(min_miss) if np.isfinite(min_miss) else None

    return {
        "min_miss_distance": finite_min,
        "max_probability": float(max_prob),
        "max_risk": float(max_risk),
        "high_risk_count": int(len(high_ids)),
        "high_risk_ids": sorted(list(high_ids)),
        "risk_threshold": float(risk_thr),
        "escalation_threshold": float(esc_thr),
        "escalate": bool(escalate),
        "threat_level": _threat_level(finite_min, max_prob),
    }


def _dedupe_conjunctions(screening: List[Dict[str, Any]], debris_list: Sequence[Any]) -> List[Dict[str, Any]]:
    meta_by_name: Dict[str, Any] = {
        str(getattr(d, "name", f"DEB-{i+1}")): d for i, d in enumerate(debris_list)
    }
    best: Dict[str, Dict[str, Any]] = {}
    for r in screening or []:
        did = str(r.get("debris_id") or r.get("name") or "unknown")
        md = r.get("miss_distance", r.get("distance"))
        md_val = float(md) if (md is not None and np.isfinite(float(md))) else float("inf")
        cur = best.get(did)
        if cur is None or md_val < cur["_sort_md"]:
            deb_obj = meta_by_name.get(did)
            prob = r.get("probability", r.get("prob", 0.0))
            best[did] = {
                "_sort_md": md_val,
                "debris_id": did,
                "norad_id": r.get("norad_id") or getattr(deb_obj, "norad_id", None),
                "source_group": getattr(deb_obj, "source_group", None),
                "tle_age_hours": getattr(deb_obj, "tle_age_hours", None),
                "tca": r.get("tca"),
                "tca_utc": r.get("tca_utc"),
                "miss_distance": md_val if np.isfinite(md_val) else None,
                "miss_rtn_m": r.get("miss_rtn_m"),
                "relative_velocity": r.get("relative_velocity"),
                "approach_angle_deg": r.get("approach_angle_deg"),
                "encounter_type": r.get("encounter_type"),
                "probability": prob,
                "is_high_risk": bool(r.get("is_high_risk", False)),
                "inside_horizon": r.get("inside_horizon", True),
                "threat_level": _threat_level(md_val if np.isfinite(md_val) else None, prob),
            }

    ranked = sorted(best.values(), key=lambda x: x["_sort_md"])
    for item in ranked:
        item.pop("_sort_md", None)
    return ranked


def _build_meta(mode: str, dt: float, steps: int, lookahead: float) -> Dict[str, Any]:
    return {
        "mode": mode,
        "dt": float(dt),
        "steps": int(steps),
        "lookahead": float(lookahead),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "uncertainty_note": "Screening risk uses anisotropic RTN TLE uncertainty assumptions; Engine-2 confirms via adaptive RK45 and Chan B-plane integration.",
        "settings_snapshot": {
            "DT": getattr(settings, "DT", None),
            "STEPS": getattr(settings, "STEPS", None),
            "LOOKAHEAD_SEC": lookahead,
            "DANGER_RADIUS": getattr(settings, "DANGER_RADIUS", None),
            "SCREENING_ESCALATION_THRESHOLD": getattr(settings, "SCREENING_ESCALATION_THRESHOLD", None),
            "SCREENING_RISK_THRESHOLD": getattr(settings, "SCREENING_RISK_THRESHOLD", None),
        },
    }


def _confirm_candidates_engine2(
    satellite: Any,
    debris_list: Sequence[Any],
    target_ids: Sequence[str],
    tca_by_id: Dict[str, float],
    lookahead: float,
    dt: float,
    max_confirmations: int = 5,
    drag_density_scale: float = 1.0,
) -> List[Dict[str, Any]]:
    adaptive_threshold = float(getattr(settings, "CONFIRM_ESCALATION_THRESHOLD", 5000.0))
    sat_ent = _as_entity(satellite)

    by_name: Dict[str, Any] = {str(getattr(d, "name", "")): d for d in debris_list}
    confirmations: List[Dict[str, Any]] = []

    for did in list(target_ids)[: int(max_confirmations)]:
        d = by_name.get(str(did))
        if d is None:
            continue
        deb_ent = _as_entity(d)
        # Bound confirmation window sensibly around TCA while keeping full fidelity
        est_tca = tca_by_id.get(str(did))
        if est_tca is not None and np.isfinite(est_tca) and est_tca > 0.0:
            confirm_duration = min(float(lookahead), max(60.0, float(est_tca) + 180.0))
        else:
            confirm_duration = float(lookahead)

        confirm_dt = max(float(dt), min(10.0, confirm_duration / 180.0))
        engine2 = Engine2(
            dt=confirm_dt,
            adaptive_threshold=adaptive_threshold,
            enable_drag=True,
            drag_density_scale=drag_density_scale,
        )
        res = engine2.run(sat_ent, deb_ent, duration=confirm_duration, use_engine1_escalation=False)
        res["debris_id"] = str(did)
        res["norad_id"] = getattr(d, "norad_id", None)
        res["source_group"] = getattr(d, "source_group", None)
        res["confirmation_window_s"] = float(confirm_duration)
        res["threat_level"] = _threat_level(res.get("miss_distance"), res.get("collision_probability"))
        confirmations.append(res)

    confirmations.sort(key=lambda x: float(x.get("miss_distance", float("inf"))))
    return confirmations


def run_from_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    mode = str(payload.get("mode", "auto")).lower().strip()
    dt = float(payload.get("dt", getattr(settings, "DT", 1.0)))
    lookahead_raw = float(
        payload.get("lookahead", getattr(settings, "LOOKAHEAD_SEC", dt * getattr(settings, "STEPS", 600)))
    )
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(lookahead_raw) or lookahead_raw <= 0:
        raise ValueError("dt and lookahead must be finite positive numbers")
    if mode not in {"engine1", "engine2", "auto", "pipeline"}:
        raise ValueError("unknown simulation mode")
    lookahead = clamp_lookahead(lookahead_raw)

    use_tle = ("satellite_tle" in payload)
    if use_tle:
        satellite, debris_list = _build_entities_from_tle(payload)
    else:
        satellite, debris_list = _build_entities_from_manual(payload)

    steps = int(max(1, np.ceil(float(lookahead) / float(dt))))

    # ---------- engine2 only ----------
    if mode == "engine2":
        adaptive_threshold = float(getattr(settings, "CONFIRM_ESCALATION_THRESHOLD", 5000.0))
        engine2 = Engine2(dt=dt, adaptive_threshold=adaptive_threshold, enable_drag=True)

        sat_ent = _as_entity(satellite)
        out: List[Dict[str, Any]] = []
        for d in debris_list:
            deb_ent = _as_entity(d)
            res = engine2.run(sat_ent, deb_ent, duration=float(lookahead), use_engine1_escalation=False)
            res.setdefault("debris_id", getattr(d, "name", getattr(d, "id", "debris")))
            res["norad_id"] = getattr(d, "norad_id", None)
            res["threat_level"] = _threat_level(res.get("miss_distance"), res.get("collision_probability"))
            out.append(res)

        meta = _build_meta("engine2", dt, steps, lookahead)
        return {"meta": meta, "results": out}

    # ---------- engine1 screening (auto/pipeline/engine1) ----------
    results, pos_sat, pos_deb = run_simulation(
        "engine1", satellite, debris_list, dt=dt, steps=steps, horizon=lookahead
    )

    meta = _build_meta(mode, dt, steps, lookahead)

    formatted_results: List[Dict[str, Any]] = []
    for r in results or []:
        step = int(r.get("step", 0))
        formatted_results.append(
            {
                "step": step,
                "step_time": float(r.get("step_time", step * dt)),
                "debris_id": r.get("debris_id") or r.get("name"),
                "norad_id": r.get("norad_id"),
                "distance": r.get("distance"),
                "tca": r.get("tca"),
                "tca_utc": r.get("tca_utc"),
                "miss_distance": r.get("miss_distance"),
                "miss_rtn_m": r.get("miss_rtn_m"),
                "approach_angle_deg": r.get("approach_angle_deg"),
                "encounter_type": r.get("encounter_type"),
                "inside_horizon": r.get("inside_horizon"),
                "relative_velocity": r.get("relative_velocity"),
                "probability": r.get("probability", r.get("prob")),
                "risk": r.get("risk"),
                "is_high_risk": r.get("is_high_risk"),
            }
        )

    top_conjunctions = _dedupe_conjunctions(results, debris_list)

    resp: Dict[str, Any] = {
        "meta": meta,
        "results": formatted_results,
        "summary": _compute_summary(results),
        "top_conjunctions": top_conjunctions,
        "trajectories": {
            "satellite": pos_sat,
            "debris": pos_deb,
        },
    }

    if mode in ("pipeline", "auto"):
        max_candidates = int(payload.get("max_candidates", 10))
        risky = shortlist(results, max_candidates=max_candidates)
        resp["shortlist"] = risky

        tca_by_id = {
            str(c["debris_id"]): float(c["tca"])
            for c in top_conjunctions
            if c.get("tca") is not None
        }
        risky_ids = [str(r.get("debris_id")) for r in risky if r.get("debris_id")]

        if risky_ids:
            max_conf = int(payload.get("max_confirmations", 5 if mode == "auto" else max_candidates))
            resp["confirmations"] = _confirm_candidates_engine2(
                satellite=satellite,
                debris_list=debris_list,
                target_ids=risky_ids,
                tca_by_id=tca_by_id,
                lookahead=lookahead,
                dt=dt,
                max_confirmations=max_conf,
            )
        elif mode == "pipeline":
            resp["confirmations"] = []

    return resp


def run_live_scan(
    target_norad_id: int = 25544,
    groups: Optional[Sequence[str]] = None,
    force_refresh: bool = True,
    lookahead: float = 5400.0,
    altitude_buffer_km: float = 150.0,
    max_debris: int = 120,
    max_confirmations: int = 5,
    compute_avoidance: bool = True,
    avoidance_delta_v_ms: float = 0.5,
    allow_stale_fallback: bool = True,
) -> Dict[str, Any]:
    """
    One-click fully automatic Live Space Scan pipeline:
      1. Pulls fresh live TLEs directly from CelesTrak (no static local NORAD list).
      2. Filters catalog via Hoots perigee/apogee orbital-shell overlap.
      3. Runs C++-vectorized SGP4 Engine-1 screening across all matched live debris.
      4. Automatically escalates risky (or closest) conjunctions to Engine-2 RK45 confirmation.
      5. Computes a physics-verified RTN collision avoidance maneuver for the #1 closest threat.
      6. Packages live target telemetry + downsampled 3D trajectories for the Space Lab UI.
    """
    from src.data.live_catalog import fetch_live_scan_package
    from src.space.weather import fetch_space_weather

    t_start = time.perf_counter()
    lookahead = clamp_lookahead(float(lookahead))
    epoch0 = datetime.now(timezone.utc)

    # Fetch live space weather (cached 15m, non-blocking quiet fallback) to modulate LEO drag
    try:
        weather_data = fetch_space_weather(force_refresh=False, timeout=4.0)
        drag_scale = float(weather_data.get("leo_drag_model", {}).get("drag_density_scale", 1.0))
    except Exception:
        weather_data = None
        drag_scale = 1.0

    pkg = fetch_live_scan_package(
        target_norad_id=int(target_norad_id),
        groups=groups,
        force_refresh=bool(force_refresh),
        altitude_buffer_km=float(altitude_buffer_km),
        max_debris=int(max_debris),
        allow_stale_fallback=bool(allow_stale_fallback),
    )

    target_rec = pkg["target"]
    debris_recs = pkg["debris"]

    payload = {
        "epoch_utc": epoch0.isoformat(),
        "satellite_tle": target_rec,
        "debris_tles": debris_recs,
    }
    satellite, debris_list = _build_entities_from_tle(payload)

    # Live target orbital telemetry & sub-satellite ground position
    target_elems = orbital_elements_from_state(satellite.position, satellite.velocity)
    target_geo = teme_to_geodetic(satellite.position, epoch0)

    # Stage 1: Vectorized SGP4 Screening
    engine1 = Engine1()
    sample_dt = float(getattr(settings, "ENGINE1_SGP4_SAMPLE_DT", 10.0))
    steps = int(max(2, np.ceil(lookahead / sample_dt)))
    raw_e1 = engine1.run(satellite, debris_list, dt=sample_dt, steps=steps, horizon=lookahead)

    screening_rows = raw_e1.get("screening") or []
    per_debris = raw_e1.get("per_debris") or _dedupe_conjunctions(screening_rows, debris_list)
    pos_sat = raw_e1.get("positions_sat") or []
    pos_deb = raw_e1.get("positions_debris") or []

    # Enrich per_debris with catalog metadata and threat level
    rec_by_name = {str(d.name): d for d in debris_list}
    top_conjunctions: List[Dict[str, Any]] = []
    for item in per_debris:
        did = str(item.get("debris_id"))
        deb_obj = rec_by_name.get(did)
        md = item.get("miss_distance")
        prob = item.get("probability")
        top_conjunctions.append(
            {
                **item,
                "norad_id": item.get("norad_id") or getattr(deb_obj, "norad_id", None),
                "source_group": getattr(deb_obj, "source_group", None),
                "tle_age_hours": getattr(deb_obj, "tle_age_hours", None),
                "threat_level": _threat_level(md, prob),
            }
        )
    top_conjunctions.sort(key=lambda c: float(c.get("miss_distance", float("inf"))))

    summary = _compute_summary(screening_rows)
    summary["screened_objects"] = len(top_conjunctions)
    summary["skipped_sgp4_objects"] = len(raw_e1.get("skipped_debris") or [])

    # Stage 2: Automatic Engine-2 RK45 Confirmation
    risky = shortlist(screening_rows, max_candidates=max_confirmations)
    confirm_ids = [str(r.get("debris_id")) for r in risky if r.get("debris_id")]
    if not confirm_ids and top_conjunctions:
        # Even when nominal, confirm the closest 1-3 real approaches via Engine-2 RK45
        confirm_ids = [str(c["debris_id"]) for c in top_conjunctions[: min(3, max_confirmations)]]

    tca_by_id = {
        str(c["debris_id"]): float(c["tca"])
        for c in top_conjunctions
        if c.get("tca") is not None
    }
    confirmations = _confirm_candidates_engine2(
        satellite=satellite,
        debris_list=debris_list,
        target_ids=confirm_ids,
        tca_by_id=tca_by_id,
        lookahead=lookahead,
        dt=2.0,
        max_confirmations=max_confirmations,
        drag_density_scale=drag_scale,
    )

    # Stage 3: Physics-Verified Avoidance Maneuver for the #1 closest conjunction
    avoidance = None
    if compute_avoidance and confirmations:
        primary = confirmations[0]
        primary_id = str(primary["debris_id"])
        primary_deb = rec_by_name.get(primary_id)
        if primary_deb is not None:
            est_tca = float(primary.get("closest_time") or tca_by_id.get(primary_id) or min(lookahead, 900.0))
            # Optimize burn well before TCA when possible (up to 1/4 orbit lead, or t=0 if TCA is soon)
            burn_time = max(0.0, est_tca - min(1800.0, 0.75 * est_tca)) if est_tca > 120.0 else 0.0
            opt_duration = min(lookahead, max(120.0, est_tca + 180.0))
            if burn_time >= opt_duration - 30.0:
                burn_time = 0.0
            try:
                avoidance = optimize_avoidance_maneuver(
                    satellite=_as_entity(satellite),
                    debris=_as_entity(primary_deb),
                    duration=opt_duration,
                    delta_v_ms=float(avoidance_delta_v_ms),
                    burn_time_s=float(burn_time),
                    enable_drag=True,
                    drag_density_scale=drag_scale,
                )
                avoidance["target_debris_id"] = primary_id
                avoidance["target_norad_id"] = getattr(primary_deb, "norad_id", None)
            except Exception as exc:
                avoidance = {"verified": False, "error": str(exc), "target_debris_id": primary_id}

    # Downsampled 3D trajectories for target + top 12 closest debris objects
    idx_by_name = {str(getattr(d, "name", f"debris_{i}")): i for i, d in enumerate(debris_list)}
    debris_tracks: List[Dict[str, Any]] = []
    for c in top_conjunctions[:12]:
        did = str(c["debris_id"])
        d_idx = idx_by_name.get(did)
        if d_idx is not None and d_idx < len(pos_deb) and pos_deb[d_idx]:
            debris_tracks.append(
                {
                    "debris_id": did,
                    "norad_id": c.get("norad_id"),
                    "miss_distance": c.get("miss_distance"),
                    "threat_level": c.get("threat_level"),
                    "points_eci_m": _downsample_track(pos_deb[d_idx], max_points=120),
                }
            )

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

    return {
        "meta": {
            **_build_meta("live-scan", sample_dt, steps, lookahead),
            "elapsed_ms": elapsed_ms,
            "drag_density_scale": drag_scale,
        },
        "live_meta": pkg["live_meta"],
        "space_weather": weather_data,
        "target": {
            "name": target_rec["name"],
            "norad_id": target_rec["norad_id"],
            "intl_designator": target_rec.get("intl_designator"),
            "tle_epoch_utc": target_rec.get("tle_epoch_utc"),
            "tle_age_hours": target_rec.get("tle_age_hours"),
            "freshness": target_rec.get("freshness"),
            "position_eci_m": [float(x) for x in satellite.position],
            "velocity_eci_ms": [float(x) for x in satellite.velocity],
            "geodetic": target_geo,
            "orbital_elements": target_elems,
        },
        "summary": summary,
        "top_conjunctions": top_conjunctions[:30],
        "shortlist": risky,
        "confirmations": confirmations,
        "avoidance": avoidance,
        "trajectories": {
            "frame": "TEME",
            "satellite": _downsample_track(pos_sat, max_points=180),
            "debris": debris_tracks,
        },
    }


def run_avoidance_from_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    lookahead = clamp_lookahead(float(payload.get("lookahead", 900.0)))
    delta_v_ms = float(payload.get("delta_v_ms", 0.5))
    burn_time_s = float(payload.get("burn_time_s", 0.0))
    dt = payload.get("dt")

    use_tle = ("satellite_tle" in payload)
    if use_tle:
        satellite, debris_list = _build_entities_from_tle(payload)
    else:
        satellite, debris_list = _build_entities_from_manual(payload)

    if not debris_list:
        raise ValueError("At least one debris object is required for avoidance optimization")

    target_name = payload.get("debris_id")
    chosen = debris_list[0]
    if target_name:
        for d in debris_list:
            if getattr(d, "name", None) == target_name:
                chosen = d
                break

    plan = optimize_avoidance_maneuver(
        satellite=_as_entity(satellite),
        debris=_as_entity(chosen),
        duration=lookahead,
        delta_v_ms=delta_v_ms,
        burn_time_s=burn_time_s,
        dt=(float(dt) if dt is not None else None),
        enable_drag=bool(payload.get("enable_drag", True)),
        min_perigee_km=float(payload.get("min_perigee_km", 160.0)),
    )
    plan["target_debris_id"] = getattr(chosen, "name", "debris")
    plan["target_norad_id"] = getattr(chosen, "norad_id", None)
    return plan


def run_trade_space_from_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    lookahead = clamp_lookahead(float(payload.get("lookahead", 900.0)))
    delta_v_ms = float(payload.get("delta_v_ms", 0.5))
    n_points = int(payload.get("n_points", 6))

    use_tle = ("satellite_tle" in payload)
    if use_tle:
        satellite, debris_list = _build_entities_from_tle(payload)
    else:
        satellite, debris_list = _build_entities_from_manual(payload)

    if not debris_list:
        raise ValueError("At least one debris object is required for trade-space analysis")

    chosen = debris_list[0]
    target_name = payload.get("debris_id")
    if target_name:
        for d in debris_list:
            if getattr(d, "name", None) == target_name:
                chosen = d
                break

    ts = compute_burn_trade_space(
        satellite=_as_entity(satellite),
        debris=_as_entity(chosen),
        duration=lookahead,
        delta_v_ms=delta_v_ms,
        n_points=n_points,
        enable_drag=bool(payload.get("enable_drag", True)),
    )
    ts["target_debris_id"] = getattr(chosen, "name", "debris")
    ts["target_norad_id"] = getattr(chosen, "norad_id", None)
    return ts


def run_monte_carlo_from_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    lookahead = clamp_lookahead(float(payload.get("lookahead", 600.0)))
    dt = float(payload.get("dt", 2.0))
    num_samples = int(payload.get("num_simulations", 100))
    seed = payload.get("seed")

    use_tle = ("satellite_tle" in payload)
    if use_tle:
        satellite, debris_list = _build_entities_from_tle(payload)
    else:
        satellite, debris_list = _build_entities_from_manual(payload)

    if not debris_list:
        raise ValueError("At least one debris object is required for Monte Carlo analysis")

    target_name = payload.get("debris_id")
    chosen = debris_list[0]
    if target_name:
        for d in debris_list:
            if getattr(d, "name", None) == target_name:
                chosen = d
                break

    engine2 = Engine2(
        dt=dt,
        adaptive_threshold=float(getattr(settings, "CONFIRM_ESCALATION_THRESHOLD", 5000.0)),
        enable_drag=bool(payload.get("enable_drag", True)),
    )
    mc = engine2.run_monte_carlo(
        satellite=_as_entity(satellite),
        debris=_as_entity(chosen),
        duration=lookahead,
        N=num_samples,
        use_engine1_escalation=False,
        seed=seed,
    )
    mc["target_debris_id"] = getattr(chosen, "name", "debris")
    mc["lookahead"] = float(lookahead)
    return mc
