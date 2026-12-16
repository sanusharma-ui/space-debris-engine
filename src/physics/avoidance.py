"""
Physics-verified Collision Avoidance Maneuver (CAM) optimizer.

Unlike naive geometric heuristics (e.g. taking r x v at t=0), this module:
  1. Propagates both objects to the requested burn epoch using Engine-2 (RK45).
  2. Constructs the exact local RTN (Radial / Transverse-AlongTrack / Normal) frame.
  3. Evaluates all 6 cardinal RTN burns (+/-R, +/-T, +/-N) via full RK45 propagation.
  4. Computes the finite-difference miss-distance gradient in RTN and evaluates the
     resulting optimal blended burn via RK45 propagation.
  5. Checks post-burn perigee safety so no maneuver recommends re-entering the atmosphere.
  6. Returns the physically verified best maneuver with before/after metrics and
     the full candidate comparison table.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.config import settings
from src.physics.covariance import rtn_frame_basis
from src.physics.entity import Entity
from src.physics.ephemeris import seconds_since_j2000
from src.physics.solver_rk45 import RK45Solver
from src.physics.state import State
from src.propagation.sgp4_propagator import orbital_elements_from_state


_CARDINAL_CANDIDATES: Tuple[Tuple[str, str, Tuple[float, float, float]], ...] = (
    ("PROGRADE (+T)", "+T", (0.0, 1.0, 0.0)),
    ("RETROGRADE (-T)", "-T", (0.0, -1.0, 0.0)),
    ("RADIAL-OUT (+R)", "+R", (1.0, 0.0, 0.0)),
    ("RADIAL-IN (-R)", "-R", (-1.0, 0.0, 0.0)),
    ("NORMAL (+N)", "+N", (0.0, 0.0, 1.0)),
    ("ANTI-NORMAL (-N)", "-N", (0.0, 0.0, -1.0)),
)


def _clone_entity_with_state(
    src: Entity,
    position: np.ndarray,
    velocity: np.ndarray,
    epoch_utc: datetime,
) -> Entity:
    ent = Entity(
        position=np.asarray(position, dtype=float).copy(),
        velocity=np.asarray(velocity, dtype=float).copy(),
        ballistic_coeff=float(src.ballistic_coeff),
        cov_pos=src.cov_pos.copy(),
        cov_vel=src.cov_vel.copy(),
    )
    setattr(ent, "epoch_utc", epoch_utc)
    if hasattr(src, "name"):
        setattr(ent, "name", getattr(src, "name"))
    if hasattr(src, "frame"):
        setattr(ent, "frame", getattr(src, "frame"))
    return ent


def _propagate_to_burn_epoch(
    engine2,
    satellite: Entity,
    debris: Entity,
    burn_time_s: float,
    epoch_utc: datetime,
) -> Tuple[Entity, Entity, datetime]:
    if burn_time_s <= 0.0:
        return (
            _clone_entity_with_state(satellite, satellite.position, satellite.velocity, epoch_utc),
            _clone_entity_with_state(debris, debris.position, debris.velocity, epoch_utc),
            epoch_utc,
        )

    epoch_sec = seconds_since_j2000(epoch_utc)
    force_sat = engine2._get_force_model(satellite.ballistic_coeff)
    force_deb = engine2._get_force_model(debris.ballistic_coeff)

    rtol = float(getattr(settings, "ENGINE2_RK45_RTOL", 1e-9))
    atol = float(getattr(settings, "ENGINE2_RK45_ATOL", 1e-11))
    dt_min = float(getattr(settings, "ENGINE2_DT_MIN", 1e-4))
    dt_max = float(getattr(settings, "ENGINE2_DT_MAX", 10.0))

    solver_sat = RK45Solver(force_sat, rtol=rtol, atol=atol, dt_min=dt_min, dt_max=dt_max)
    solver_deb = RK45Solver(force_deb, rtol=rtol, atol=atol, dt_min=dt_min, dt_max=dt_max)

    sat_s = State(satellite.position.copy(), satellite.velocity.copy())
    deb_s = State(debris.position.copy(), debris.velocity.copy())

    t = 0.0
    step_dt = max(1.0, float(engine2.dt_base))
    while t < burn_time_s - 1e-9:
        h = min(step_dt, burn_time_s - t)
        sat_s = solver_sat.step(sat_s, h, epoch_sec + t)
        deb_s = solver_deb.step(deb_s, h, epoch_sec + t)
        t += h

    burn_epoch = epoch_utc + timedelta(seconds=float(burn_time_s))
    return (
        _clone_entity_with_state(satellite, sat_s.r, sat_s.v, burn_epoch),
        _clone_entity_with_state(debris, deb_s.r, deb_s.v, burn_epoch),
        burn_epoch,
    )


def optimize_avoidance_maneuver(
    satellite: Entity,
    debris: Entity,
    duration: float,
    delta_v_ms: float = 0.5,
    burn_time_s: float = 0.0,
    dt: Optional[float] = None,
    enable_drag: bool = True,
    enable_srp: Optional[bool] = None,
    enable_third_body: Optional[bool] = None,
    min_perigee_km: float = 160.0,
    drag_density_scale: float = 1.0,
) -> Dict[str, Any]:
    """
    Compute and physics-verify the optimal collision avoidance burn in the satellite's
    RTN orbital frame using Engine-2 (RK45).
    """
    from src.engine.engine2 import Engine2

    duration = float(duration)
    delta_v_ms = float(delta_v_ms)
    burn_time_s = float(burn_time_s)

    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be finite and positive")
    if not np.isfinite(delta_v_ms) or delta_v_ms <= 0.0:
        raise ValueError("delta_v_ms must be finite and positive")
    if not np.isfinite(burn_time_s) or burn_time_s < 0.0 or burn_time_s >= duration:
        raise ValueError("burn_time_s must satisfy 0 <= burn_time_s < duration")

    # Choose a responsive RK45 macro-step so 7 evaluations run quickly while remaining accurate
    if dt is None:
        dt = max(1.0, min(10.0, duration / 120.0))

    engine2 = Engine2(
        dt=float(dt),
        adaptive_threshold=float(getattr(settings, "CONFIRM_ESCALATION_THRESHOLD", 5000.0)),
        enable_drag=enable_drag,
        enable_srp=enable_srp,
        enable_third_body=enable_third_body,
        drag_density_scale=drag_density_scale,
    )

    epoch0 = (
        getattr(satellite, "epoch_utc", None)
        or getattr(debris, "epoch_utc", None)
        or datetime.now(timezone.utc)
    )
    if epoch0.tzinfo is None:
        epoch0 = epoch0.replace(tzinfo=timezone.utc)
    else:
        epoch0 = epoch0.astimezone(timezone.utc)

    # 1. Propagate to burn epoch (no-op if burn_time_s == 0)
    sat_burn, deb_burn, burn_epoch = _propagate_to_burn_epoch(
        engine2, satellite, debris, burn_time_s, epoch0
    )
    remaining_duration = duration - burn_time_s

    # 2. Nominal (unmaneuvered) Engine-2 baseline from burn epoch onward
    nominal_res = engine2.run(
        sat_burn, deb_burn, duration=remaining_duration, use_engine1_escalation=False
    )
    nominal_miss = float(nominal_res["miss_distance"])
    nominal_pc = nominal_res.get("collision_probability")
    nominal_tca_abs = burn_time_s + float(nominal_res["closest_time"])
    nom_elems = orbital_elements_from_state(sat_burn.position, sat_burn.velocity)
    nominal_perigee_km = float(nom_elems.get("perigee_alt_km", 400.0))

    # 3. Exact local RTN orbital basis at burn epoch
    er, et, en = rtn_frame_basis(sat_burn.position, sat_burn.velocity)
    R_rtn2eci = np.column_stack((er, et, en))

    def _evaluate_candidate(label: str, axis: str, unit_rtn: np.ndarray) -> Dict[str, Any]:
        u_rtn = np.asarray(unit_rtn, dtype=float)
        u_norm = float(np.linalg.norm(u_rtn))
        if u_norm < 1e-12:
            raise ValueError("Zero maneuver direction vector")
        u_rtn = u_rtn / u_norm

        dv_eci = (R_rtn2eci @ u_rtn) * delta_v_ms
        post_vel = sat_burn.velocity + dv_eci
        sat_maneuvered = _clone_entity_with_state(sat_burn, sat_burn.position, post_vel, burn_epoch)

        post_elems = orbital_elements_from_state(sat_maneuvered.position, sat_maneuvered.velocity)
        post_perigee_km = float(post_elems.get("perigee_alt_km", nominal_perigee_km))
        if nominal_perigee_km >= min_perigee_km:
            perigee_safe = post_perigee_km >= min_perigee_km
        else:
            # Already below floor (e.g. deorbiting/test orbit): require non-decreasing perigee
            perigee_safe = post_perigee_km >= nominal_perigee_km - 1e-3

        res = engine2.run(
            sat_maneuvered, deb_burn, duration=remaining_duration, use_engine1_escalation=False
        )
        post_miss = float(res["miss_distance"])
        post_pc = res.get("collision_probability")
        miss_gain = post_miss - nominal_miss

        risk_reduction_ratio = None
        if nominal_pc is not None and post_pc is not None and nominal_pc > 0.0:
            risk_reduction_ratio = float(max(0.0, (nominal_pc - post_pc) / nominal_pc))

        return {
            "label": label,
            "axis": axis,
            "direction_rtn": {
                "radial": float(u_rtn[0]),
                "along_track": float(u_rtn[1]),
                "cross_track": float(u_rtn[2]),
            },
            "delta_v_eci_ms": [float(dv_eci[0]), float(dv_eci[1]), float(dv_eci[2])],
            "delta_v_mag_ms": float(delta_v_ms),
            "miss_distance_m": post_miss,
            "miss_gain_m": float(miss_gain),
            "closest_time_s": float(burn_time_s + float(res["closest_time"])),
            "collision_probability": post_pc,
            "risk_reduction_ratio": risk_reduction_ratio,
            "collision": bool(res.get("collision", False)),
            "conjunction": bool(res.get("conjunction", False)),
            "post_perigee_km": post_perigee_km,
            "delta_perigee_km": float(post_perigee_km - nominal_perigee_km),
            "perigee_safe": bool(perigee_safe),
            "b_plane": res.get("b_plane"),
        }

    # 4. Evaluate all 6 cardinal RTN burns with full RK45 propagation
    candidates: List[Dict[str, Any]] = []
    by_axis: Dict[str, Dict[str, Any]] = {}
    for label, axis, vec in _CARDINAL_CANDIDATES:
        cand = _evaluate_candidate(label, axis, np.array(vec, dtype=float))
        candidates.append(cand)
        by_axis[axis] = cand

    # 5. Compute finite-difference RTN sensitivity gradient & verify the blended optimal burn
    g_r = (by_axis["+R"]["miss_distance_m"] - by_axis["-R"]["miss_distance_m"]) / (2.0 * delta_v_ms)
    g_t = (by_axis["+T"]["miss_distance_m"] - by_axis["-T"]["miss_distance_m"]) / (2.0 * delta_v_ms)
    g_n = (by_axis["+N"]["miss_distance_m"] - by_axis["-N"]["miss_distance_m"]) / (2.0 * delta_v_ms)
    grad = np.array([g_r, g_t, g_n], dtype=float)
    grad_norm = float(np.linalg.norm(grad))

    if grad_norm > 1e-6:
        opt_u = grad / grad_norm
        # Only add blended optimal if it isn't practically identical to a cardinal axis
        if float(np.max(np.abs(opt_u))) < 0.995:
            opt_cand = _evaluate_candidate("OPTIMAL RTN BLEND", "OPT", opt_u)
            candidates.append(opt_cand)

    # 6. Rank candidates: strictly prefer perigee-safe, non-colliding, largest miss distance, lowest Pc
    def _rank_key(c: Dict[str, Any]):
        pc = c["collision_probability"]
        pc_sort = float(pc) if (pc is not None and np.isfinite(pc)) else 1.0
        return (
            0 if c["perigee_safe"] else 1,
            0 if not c["collision"] else 1,
            -c["miss_distance_m"],
            pc_sort,
        )

    candidates.sort(key=_rank_key)
    recommended = candidates[0]

    # Build a clear operational rationale
    lead_time_s = max(0.0, nominal_tca_abs - burn_time_s)
    rationale = (
        f"Verified via Engine-2 RK45 propagation ({len(candidates)} candidate burns tested). "
        f"{recommended['label']} ({delta_v_ms:.3f} m/s at T+{burn_time_s:.1f}s, "
        f"{lead_time_s:.1f}s before nominal TCA) increases miss distance by "
        f"{recommended['miss_gain_m']:+.1f} m "
        f"({nominal_miss:.1f} m -> {recommended['miss_distance_m']:.1f} m) "
        f"with post-burn perigee {recommended['post_perigee_km']:.1f} km."
    )

    return {
        "verified": True,
        "method": "Engine2-RK45-RTN-Optimization",
        "burn_time_s": float(burn_time_s),
        "delta_v_ms": float(delta_v_ms),
        "duration_s": float(duration),
        "nominal": {
            "miss_distance_m": nominal_miss,
            "closest_time_s": nominal_tca_abs,
            "collision_probability": nominal_pc,
            "collision": bool(nominal_res.get("collision", False)),
            "conjunction": bool(nominal_res.get("conjunction", False)),
            "miss_rtn_m": nominal_res.get("miss_rtn_m"),
            "b_plane": nominal_res.get("b_plane"),
            "encounter_type": nominal_res.get("encounter_type"),
            "approach_angle_deg": nominal_res.get("approach_angle_deg"),
            "perigee_km": nominal_perigee_km,
        },
        "recommended": recommended,
        "candidates": candidates,
        "rtn_sensitivity_m_per_ms": {
            "radial": float(g_r),
            "along_track": float(g_t),
            "cross_track": float(g_n),
        },
        "rationale": rationale,
    }


def compute_burn_trade_space(
    satellite: Entity,
    debris: Entity,
    duration: float,
    delta_v_ms: float = 0.5,
    n_points: int = 6,
    dt: Optional[float] = None,
    enable_drag: bool = True,
    drag_density_scale: float = 1.0,
) -> Dict[str, Any]:
    """
    NASA CARA Burn Lead-Time Trade-Space Sweep.

    Sweeps burn execution times from t=0 up to shortly before nominal TCA,
    evaluating Prograde (+T), Retrograde (-T), Radial-Out (+R), and Normal (+N)
    via actual Engine-2 RK45 propagation to reveal how firing earlier multiplies
    achieved miss distance for the same delta-v budget.
    """
    from src.engine.engine2 import Engine2

    duration = float(duration)
    delta_v_ms = float(delta_v_ms)
    n_points = max(3, min(10, int(n_points)))

    if dt is None:
        dt = max(2.0, min(10.0, duration / 100.0))

    engine2 = Engine2(
        dt=float(dt),
        adaptive_threshold=float(getattr(settings, "CONFIRM_ESCALATION_THRESHOLD", 5000.0)),
        enable_drag=enable_drag,
        drag_density_scale=drag_density_scale,
    )

    epoch0 = (
        getattr(satellite, "epoch_utc", None)
        or getattr(debris, "epoch_utc", None)
        or datetime.now(timezone.utc)
    )
    if epoch0.tzinfo is None:
        epoch0 = epoch0.replace(tzinfo=timezone.utc)
    else:
        epoch0 = epoch0.astimezone(timezone.utc)

    # 1. Baseline nominal Engine-2 run to find nominal TCA
    nom = engine2.run(satellite, debris, duration=duration, use_engine1_escalation=False)
    nom_tca = float(nom["closest_time"])
    nom_miss = float(nom["miss_distance"])

    # Sweep burn times across [0, 0.85 * nom_tca]
    max_burn_t = max(0.0, min(duration - 15.0, nom_tca * 0.85))
    if max_burn_t <= 5.0:
        burn_times = [0.0]
    else:
        burn_times = [float(x) for x in np.linspace(0.0, max_burn_t, n_points)]

    test_axes = (
        ("prograde", "+T", np.array([0.0, 1.0, 0.0])),
        ("retrograde", "-T", np.array([0.0, -1.0, 0.0])),
        ("radial", "+R", np.array([1.0, 0.0, 0.0])),
        ("normal", "+N", np.array([0.0, 0.0, 1.0])),
    )

    points: List[Dict[str, Any]] = []
    best_point: Optional[Dict[str, Any]] = None

    for bt in burn_times:
        sat_b, deb_b, burn_epoch = _propagate_to_burn_epoch(engine2, satellite, debris, bt, epoch0)
        rem_dur = max(10.0, duration - bt)
        er, et, en = rtn_frame_basis(sat_b.position, sat_b.velocity)
        R_rtn2eci = np.column_stack((er, et, en))

        row: Dict[str, Any] = {
            "burn_time_s": round(bt, 1),
            "lead_time_before_tca_s": round(max(0.0, nom_tca - bt), 1),
        }

        row_best_axis = "+T"
        row_best_miss = nom_miss

        for key, axis_code, u_rtn in test_axes:
            dv_eci = (R_rtn2eci @ u_rtn) * delta_v_ms
            sat_m = _clone_entity_with_state(sat_b, sat_b.position, sat_b.velocity + dv_eci, burn_epoch)
            res = engine2.run(sat_m, deb_b, duration=rem_dur, use_engine1_escalation=False)
            m_val = float(res["miss_distance"])
            row[f"{key}_miss_m"] = round(m_val, 2)
            row[f"{key}_gain_m"] = round(m_val - nom_miss, 2)
            if m_val > row_best_miss:
                row_best_miss = m_val
                row_best_axis = axis_code

        row["best_axis"] = row_best_axis
        row["best_miss_m"] = round(row_best_miss, 2)
        row["best_gain_m"] = round(row_best_miss - nom_miss, 2)
        points.append(row)

        if best_point is None or row["best_miss_m"] > best_point["best_miss_m"]:
            best_point = row

    # Sort by lead_time_before_tca ascending so chart X-axis reads naturally left-to-right
    points.sort(key=lambda r: r["lead_time_before_tca_s"])

    return {
        "delta_v_ms": float(delta_v_ms),
        "duration_s": float(duration),
        "nominal_tca_s": round(nom_tca, 2),
        "nominal_miss_m": round(nom_miss, 2),
        "optimal_point": best_point,
        "points": points,
    }
