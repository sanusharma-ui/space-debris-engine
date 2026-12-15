import numpy as np
from datetime import datetime, timezone, timedelta

from src.config import settings
from src.config.settings import (
    ENGINE1_DT,
    STEPS,
    COLLISION_RADIUS,
    AVOIDANCE_DELTA_V,
    ENGINE1_CW_SAMPLES,
)

from src.physics.probability import (
    collision_probability,
    collision_probability_screening,
)
from src.physics.cw_relative import cw_time_of_closest_approach
from src.physics.state import State
from src.physics.forces import NewtonianGravity, CompositeForce
from src.physics.solver import RK4Solver
from src.physics.covariance import propagate_covariance, rtn_frame_basis, rtn_covariance_to_eci

# Phase-2 SGP4 helper
from sgp4.api import Satrec
from src.propagation.sgp4_propagator import (
    satrec_from_tle,
    propagate_teme_m,
    propagate_teme_array_m,
)

_ORIGINAL_PROPAGATE_TEME_M = propagate_teme_m


def _has_tle(obj) -> bool:
    return (
        hasattr(obj, "tle1")
        and hasattr(obj, "tle2")
        and bool(getattr(obj, "tle1", None))
        and bool(getattr(obj, "tle2", None))
    )


def _parabolic_tca_refine(times: np.ndarray, dists: np.ndarray, idx: int) -> tuple[float, float]:
    """
    3-point parabolic refinement around idx (idx-1, idx, idx+1).
    Returns (t_refined, d_refined). If not possible, returns sample time/dist.
    """
    if idx <= 0 or idx >= len(times) - 1:
        return float(times[idx]), float(dists[idx])

    t0, t1, t2 = float(times[idx - 1]), float(times[idx]), float(times[idx + 1])
    y0, y1, y2 = float(dists[idx - 1]), float(dists[idx]), float(dists[idx + 1])

    denom = (y0 - 2.0 * y1 + y2)
    if abs(denom) < 1e-12:
        return t1, y1

    # vertex location (assumes uniform dt)
    dt = t1 - t0
    delta = 0.5 * (y0 - y2) / denom
    t_star = t1 + delta * dt
    t_star = max(t0, min(t2, t_star))

    # approximate distance at vertex
    y_star = y1 - 0.25 * (y0 - y2) * delta
    return float(t_star), float(max(0.0, y_star))


class Engine1:
    """
    ENGINE-1 (STAGE-1): Fast probabilistic screening engine.
    Conservative, physics-aware screening (CW + covariance propagation to TCA).
    Phase-2 adds SGP4 screening if TLE is present (TEME frame).
    """

    def __init__(self):
        force_model = CompositeForce(NewtonianGravity())
        self.solver = RK4Solver(force_model)

    def _screening_risk_threshold(self) -> float:
        return float(
            getattr(
                settings,
                "SCREENING_RISK_THRESHOLD",
                getattr(settings, "RISK_THRESHOLD", 1e-6),
            )
        )

    def _screening_escalation_threshold(self) -> float:
        return float(
            getattr(
                settings,
                "SCREENING_ESCALATION_THRESHOLD",
                getattr(settings, "ESCALATION_THRESHOLD", 5000.0),
            )
        )

    def _screening_process_noise_sigma(self, prop_t: float) -> float:
        """
        Conservative process noise inflation (meters, 1-sigma).
        Uses settings knobs introduced in Phase-1.
        """
        growth = float(getattr(settings, "SCREENING_POS_GROWTH_M_PER_S", 0.01))
        floor = float(getattr(settings, "SCREENING_POS_GROWTH_FLOOR_M", 1.0))
        cap = float(getattr(settings, "SCREENING_POS_GROWTH_CAP_M", 250.0))
        q = max(floor, growth * float(prop_t))
        q = min(q, cap)
        return float(q)

    # -------------------------
    # Phase-2: SGP4 screening
    # -------------------------
    def _run_sgp4_screening(self, satellite, debris_list, horizon: float):
        sample_dt = float(getattr(settings, "ENGINE1_SGP4_SAMPLE_DT", 10.0))
        sample_dt = max(1.0, sample_dt)

        lookback = 0.0

        sigma0 = float(getattr(settings, "ENGINE1_SIGMA0", getattr(settings, "DEFAULT_POS_STD", 100.0)))
        k = float(getattr(settings, "ENGINE1_COV_GROWTH_RATE", 0.02))

        risk_thr = self._screening_risk_threshold()
        esc_thr = self._screening_escalation_threshold()

        # Use a fixed epoch for this run (prefer attached epoch_utc)
        t0 = getattr(satellite, "epoch_utc", None)
        if t0 is None:
            t0 = datetime.now(timezone.utc)
        else:
            if t0.tzinfo is None:
                t0 = t0.replace(tzinfo=timezone.utc)
            else:
                t0 = t0.astimezone(timezone.utc)

        satrec_sat = getattr(satellite, "satrec", None) or satrec_from_tle(satellite.tle1, satellite.tle2)
        satrecs_deb = [
            (getattr(d, "satrec", None) or satrec_from_tle(d.tle1, d.tle2))
            for d in debris_list
        ]

        # Sample window [0, +horizon]
        times = np.linspace(0.0, float(horizon), max(2, int(np.ceil(horizon / sample_dt)) + 1))
        sample_dt = float(times[1] - times[0])
        future_mask = (times >= 0.0) & (times <= float(horizon) + 1e-9)
        future_times = times[future_mask]

        # Use C++-vectorized sgp4_array when real Satrec objects are used and
        # propagate_teme_m has not been monkeypatched (keeps unit-test mocks working).
        can_vectorize_sat = (
            isinstance(satrec_sat, Satrec)
            and (propagate_teme_m is _ORIGINAL_PROPAGATE_TEME_M)
        )

        # Precompute satellite samples
        if can_vectorize_sat:
            rs_sat, vs_sat, errs_sat = propagate_teme_array_m(satrec_sat, t0, times)
            if np.any(errs_sat != 0):
                bad = int(errs_sat[errs_sat != 0][0])
                raise RuntimeError(f"SGP4 satellite propagation error code={bad}")
        else:
            rs_sat = np.empty((len(times), 3), dtype=float)
            vs_sat = np.empty((len(times), 3), dtype=float)
            for j, t in enumerate(times):
                st = propagate_teme_m(satrec_sat, t0 + timedelta(seconds=float(t)))
                rs_sat[j, :] = st.r_m
                vs_sat[j, :] = st.v_ms

        positions_sat = [tuple(r) for r in rs_sat[future_mask]]
        positions_debris = [[] for _ in debris_list]

        results: list[dict] = []
        per_debris: list[dict] = []
        skipped_debris: list[dict] = []

        use_chan = bool(getattr(settings, "ENGINE1_USE_CHAN", False))
        do_refine = bool(getattr(settings, "ENGINE1_TCA_REFINE", True))

        for i, debris in enumerate(debris_list):
            satrec_deb = satrecs_deb[i]
            debris_id = getattr(debris, "name", f"debris_{i}")
            norad_id = getattr(debris, "norad_id", None)

            try:
                can_vec_deb = (
                    isinstance(satrec_deb, Satrec)
                    and (propagate_teme_m is _ORIGINAL_PROPAGATE_TEME_M)
                )
                if can_vec_deb:
                    rs_deb, vs_deb, errs_deb = propagate_teme_array_m(satrec_deb, t0, times)
                    if np.any(errs_deb != 0):
                        bad = int(errs_deb[errs_deb != 0][0])
                        raise RuntimeError(f"SGP4 error code={bad}")
                else:
                    rs_deb = np.empty((len(times), 3), dtype=float)
                    vs_deb = np.empty((len(times), 3), dtype=float)
                    for j, t in enumerate(times):
                        st = propagate_teme_m(satrec_deb, t0 + timedelta(seconds=float(t)))
                        rs_deb[j, :] = st.r_m
                        vs_deb[j, :] = st.v_ms
            except Exception as exc:
                skipped_debris.append({"debris_id": debris_id, "norad_id": norad_id, "error": str(exc)})
                continue

            positions_debris[i] = [tuple(r) for r in rs_deb[future_mask]]

            rel_r = rs_deb - rs_sat
            rel_v = vs_deb - vs_sat
            dists = np.linalg.norm(rel_r, axis=1)

            # Segment-level linear closest-approach scan so high-speed crossings
            # (up to ~15 km/s in LEO) between grid samples are never missed.
            dr_seg = rel_r[1:] - rel_r[:-1]
            dr_seg_sq = np.einsum("ij,ij->i", dr_seg, dr_seg)
            numer = -np.einsum("ij,ij->i", rel_r[:-1], dr_seg)
            frac = np.where(dr_seg_sq > 1e-18, np.clip(numer / np.maximum(dr_seg_sq, 1e-18), 0.0, 1.0), 0.0)
            seg_closest = rel_r[:-1] + frac[:, None] * dr_seg
            seg_dists = np.linalg.norm(seg_closest, axis=1)

            best_seg = int(np.argmin(seg_dists))
            idx = int(np.argmin(dists))
            t_seg_est = float(times[best_seg] + frac[best_seg] * (times[best_seg + 1] - times[best_seg]))
            miss_seg_est = float(seg_dists[best_seg])

            if miss_seg_est < float(dists[idx]):
                t_left = float(times[best_seg])
                t_right = float(times[best_seg + 1])
                tca_sample = t_seg_est
                miss_sample = miss_seg_est
                near_idx = best_seg if frac[best_seg] < 0.5 else (best_seg + 1)
            else:
                t_left = float(times[max(0, idx - 1)])
                t_right = float(times[min(len(times) - 1, idx + 1)])
                tca_sample = float(times[idx])
                miss_sample = float(dists[idx])
                near_idx = idx

            # Exact SGP4 Brent refinement inside the best bracket
            sat_r_tca = rs_sat[near_idx]
            sat_v_tca = vs_sat[near_idx]
            deb_r_tca = rs_deb[near_idx]
            deb_v_tca = vs_deb[near_idx]
            tca = tca_sample
            miss = miss_sample

            if do_refine and (t_right - t_left) > 1e-4:
                try:
                    from scipy.optimize import minimize_scalar

                    def _sgp4_dist_sq(t_val: float) -> float:
                        when = t0 + timedelta(seconds=float(t_val))
                        s_st = propagate_teme_m(satrec_sat, when)
                        d_st = propagate_teme_m(satrec_deb, when)
                        diff = d_st.r_m - s_st.r_m
                        return float(np.dot(diff, diff))

                    opt = minimize_scalar(
                        _sgp4_dist_sq,
                        bounds=(t_left, t_right),
                        method="bounded",
                        options={"xatol": 1e-3, "maxiter": 30},
                    )
                    cand_times = [t_left, t_right]
                    if opt.success and np.isfinite(opt.fun):
                        cand_times.append(float(opt.x))

                    best_cand = None
                    for ct in cand_times:
                        when = t0 + timedelta(seconds=float(ct))
                        st_s = propagate_teme_m(satrec_sat, when)
                        st_d = propagate_teme_m(satrec_deb, when)
                        d_val = float(np.linalg.norm(st_d.r_m - st_s.r_m))
                        if best_cand is None or d_val < best_cand[0]:
                            best_cand = (d_val, float(ct), st_s, st_d)

                    if best_cand is not None:
                        miss, tca, st_s_best, st_d_best = best_cand
                        sat_r_tca, sat_v_tca = st_s_best.r_m, st_s_best.v_ms
                        deb_r_tca, deb_v_tca = st_d_best.r_m, st_d_best.v_ms
                except Exception:
                    t_ref, _ = _parabolic_tca_refine(times, dists, idx)
                    tca = float(t_ref)
                    st_sat = propagate_teme_m(satrec_sat, t0 + timedelta(seconds=tca))
                    st_deb = propagate_teme_m(satrec_deb, t0 + timedelta(seconds=tca))
                    sat_r_tca, sat_v_tca = st_sat.r_m, st_sat.v_ms
                    deb_r_tca, deb_v_tca = st_deb.r_m, st_deb.v_ms
                    miss = float(np.linalg.norm(deb_r_tca - sat_r_tca))

            rel_pos_at_tca = deb_r_tca - sat_r_tca
            rel_vel_at_tca = deb_v_tca - sat_v_tca
            rel_speed = float(np.linalg.norm(rel_vel_at_tca))
            tca_at_boundary = (tca <= 1e-3) or (tca >= float(horizon) - 1e-3)

            # Real RTN encounter geometry in satellite's local orbital frame
            miss_rtn_m = None
            approach_angle_deg = None
            encounter_type = None
            try:
                er, et, en = rtn_frame_basis(sat_r_tca, sat_v_tca)
                miss_rtn_m = {
                    "radial": float(np.dot(rel_pos_at_tca, er)),
                    "along_track": float(np.dot(rel_pos_at_tca, et)),
                    "cross_track": float(np.dot(rel_pos_at_tca, en)),
                }
                vs_n = float(np.linalg.norm(sat_v_tca))
                vd_n = float(np.linalg.norm(deb_v_tca))
                if vs_n > 1e-6 and vd_n > 1e-6:
                    cos_ang = float(np.clip(np.dot(sat_v_tca, deb_v_tca) / (vs_n * vd_n), -1.0, 1.0))
                    approach_angle_deg = float(np.degrees(np.arccos(cos_ang)))
                    if approach_angle_deg >= 135.0:
                        encounter_type = "head-on"
                    elif approach_angle_deg >= 45.0:
                        encounter_type = "crossing"
                    else:
                        encounter_type = "co-orbital"
            except Exception:
                pass

            # Anisotropic RTN-aligned TLE covariance (along-track grows fastest due to drag/n)
            t_pos = max(0.0, float(tca))
            sig_r = max(1.0, 0.5 * sigma0 + 0.005 * t_pos)
            sig_t = max(1.0, 1.5 * sigma0 + k * t_pos)
            sig_n = max(1.0, 0.8 * sigma0 + 0.008 * t_pos)
            try:
                P_sat_cov = rtn_covariance_to_eci(sat_r_tca, sat_v_tca, sig_r, sig_t, sig_n)
                P_deb_cov = rtn_covariance_to_eci(deb_r_tca, deb_v_tca, sig_r, sig_t, sig_n)
                cov_rel = P_sat_cov + P_deb_cov
            except Exception:
                sigma_iso = max(1.0, sigma0 + k * t_pos)
                cov_rel = np.eye(3, dtype=float) * (sigma_iso ** 2)

            try:
                if use_chan:
                    p = float(
                        collision_probability(
                            miss_distance=miss,
                            cov_rel=cov_rel,
                            rel_pos=rel_pos_at_tca,
                            rel_vel=rel_vel_at_tca,
                            collision_radius=COLLISION_RADIUS,
                        )
                    )
                else:
                    p = float(
                        collision_probability_screening(
                            miss_distance=miss,
                            cov_rel=cov_rel,
                            collision_radius=COLLISION_RADIUS,
                        )
                    )
            except Exception:
                sigma_eff = max(1.0, float(np.sqrt(np.trace(cov_rel) / 3.0)))
                p = float(np.exp(-(miss ** 2) / (2.0 * sigma_eff ** 2)))

            inside_horizon = (0.0 <= float(tca) <= float(horizon))

            # CRITICAL FIX: do not flag/escalate if closest approach is outside future horizon
            flag = bool(inside_horizon and (p > risk_thr or miss < esc_thr))
            tca_utc_iso = (t0 + timedelta(seconds=float(tca))).isoformat()

            per_debris.append(
                {
                    "debris_id": debris_id,
                    "norad_id": norad_id,
                    "tca": float(tca),
                    "tca_utc": tca_utc_iso,
                    "miss_distance": float(miss),
                    "miss_rtn_m": miss_rtn_m,
                    "probability": float(p),
                    "relative_velocity": float(rel_speed),
                    "approach_angle_deg": approach_angle_deg,
                    "encounter_type": encounter_type,
                    "inside_horizon": bool(inside_horizon),
                    "tca_at_boundary": bool(tca_at_boundary),
                    "is_high_risk": bool(flag),
                }
            )

            future_dists = dists[future_mask]
            for step_idx, t in enumerate(future_times):
                results.append(
                    {
                        "step": int(step_idx),
                        "step_time": float(t),
                        "debris_id": debris_id,
                        "norad_id": norad_id,
                        "distance": float(future_dists[step_idx]),
                        "tca": float(tca),
                        "tca_utc": tca_utc_iso,
                        "miss_distance": float(miss),
                        "miss_rtn_m": miss_rtn_m,
                        "approach_angle_deg": approach_angle_deg,
                        "encounter_type": encounter_type,
                        "inside_horizon": bool(inside_horizon),
                        "tca_at_boundary": bool(tca_at_boundary),
                        "tca_window": {
                            "lookback": float(lookback),
                            "horizon": float(horizon),
                            "sample_dt": float(sample_dt),
                        },
                        "relative_velocity": float(rel_speed),
                        "probability": float(p),
                        "risk": float(p),
                        "is_high_risk": bool(flag),
                        "frame": "TEME",
                        "method": "SGP4",
                    }
                )

        per_debris.sort(key=lambda d: float(d.get("miss_distance", float("inf"))))
        in_h = [d for d in per_debris if d.get("inside_horizon")]
        min_miss = min((d["miss_distance"] for d in in_h), default=float("inf"))
        max_prob = max((d["probability"] for d in in_h), default=0.0)
        escalate = (min_miss < esc_thr) or (max_prob > risk_thr)

        summary = {
            "min_miss_distance": float(min_miss),
            "max_probability": float(max_prob),
            "max_risk": float(max_prob),
            "escalate": bool(escalate),
            "method": "SGP4",
            "frame": "TEME",
            "sample_dt": float(sample_dt),
            "lookback": float(lookback),
            "horizon": float(horizon),
            "screened_count": len(per_debris),
            "skipped_count": len(skipped_debris),
        }

        return {
            "screening": results,
            "summary": summary,
            "positions_sat": positions_sat,
            "positions_debris": positions_debris,
            "per_debris": per_debris,
            "skipped_debris": skipped_debris,
        }

    # -------------------------
    # main run
    # -------------------------
    def run(self, satellite, debris_list, dt: float = ENGINE1_DT, steps: int = STEPS, horizon: float = None):
        # Respect CLI / runtime override if present
        horizon_setting = float(getattr(settings, "LOOKAHEAD_SEC", dt * steps)) if horizon is None else float(horizon)
        horizon = min(horizon_setting, dt * steps)

        # Phase-2: if TLE exists on objects, use SGP4 screening
        if (
            bool(getattr(settings, "ENGINE1_USE_SGP4", False))
            and _has_tle(satellite)
            and all(_has_tle(d) for d in debris_list)
        ):
            print(f"[Engine1] Using horizon: {horizon}s (SGP4/TEME)")
            return self._run_sgp4_screening(satellite, debris_list, horizon=float(horizon))

        print(f"[Engine1] Using horizon: {horizon}s (CW)")

        # ---- CW screening ----
        results = []
        positions_sat = []
        positions_debris = [[] for _ in debris_list]

        state_sat = State(satellite.position.copy(), satellite.velocity.copy())
        states_deb = [State(d.position.copy(), d.velocity.copy()) for d in debris_list]

        risk_thr = self._screening_risk_threshold()
        esc_thr = self._screening_escalation_threshold()

        use_chan = bool(getattr(settings, "ENGINE1_USE_CHAN", False))

        # Phase A — one-time analysis
        analysis = {}
        for i, debris in enumerate(debris_list):
            tca, miss, rel_pos_at_tca, rel_vel_at_tca = cw_time_of_closest_approach(
                satellite.position,
                satellite.velocity,
                debris.position,
                debris.velocity,
                horizon=horizon,
                n_samples=ENGINE1_CW_SAMPLES,
            )

            if tca < 0.0 or tca > horizon:
                analysis[i] = {
                    "tca": float(tca),
                    "miss": float(miss),
                    "prob": 0.0,
                    "rel_vel": float(np.linalg.norm(rel_vel_at_tca)),
                    "flag": False,
                }
                continue

            prop_t = float(max(0.0, tca))

            # Covariance propagation (best-effort)
            try:
                Ppos_sat_t, _, _ = propagate_covariance(
                    satellite.position,
                    satellite.velocity,
                    satellite.cov_pos,
                    satellite.cov_vel,
                    prop_t,
                )
            except Exception:
                Ppos_sat_t = np.atleast_2d(satellite.cov_pos)

            try:
                Ppos_deb_t, _, _ = propagate_covariance(
                    debris.position,
                    debris.velocity,
                    debris.cov_pos,
                    debris.cov_vel,
                    prop_t,
                )
            except Exception:
                Ppos_deb_t = np.atleast_2d(debris.cov_pos)

            cov_rel = Ppos_sat_t + Ppos_deb_t

            # process noise inflation (settings-driven)
            q_sigma = self._screening_process_noise_sigma(prop_t)
            cov_rel = cov_rel + (np.eye(3) * (q_sigma ** 2))

            # Probability: Chan if enabled, else fast conservative screening
            try:
                if use_chan:
                    p = float(
                        collision_probability(
                            miss_distance=miss,
                            cov_rel=cov_rel,
                            rel_pos=rel_pos_at_tca,
                            rel_vel=rel_vel_at_tca,
                            collision_radius=COLLISION_RADIUS,
                        )
                    )
                else:
                    p = float(
                        collision_probability_screening(
                            miss_distance=miss,
                            cov_rel=cov_rel,
                            collision_radius=COLLISION_RADIUS,
                        )
                    )
            except Exception:
                try:
                    sigma = np.sqrt(np.trace(cov_rel) / 3.0)
                    sigma = max(sigma, 1.0)
                    p = float(np.exp(-(miss ** 2) / (2.0 * sigma ** 2)))
                except Exception:
                    p = 0.0

            flag = (p > risk_thr) or (miss < esc_thr)

            analysis[i] = {
                "tca": float(tca),
                "miss": float(miss),
                "prob": float(p),
                "rel_vel": float(np.linalg.norm(rel_vel_at_tca)),
                "flag": bool(flag),
            }

        # Phase B — propagation for viz / distance tracking
        current_time = 0.0
        positions_sat.append(tuple(state_sat.r))
        for i in range(len(debris_list)):
            positions_debris[i].append(tuple(states_deb[i].r))

        # record at t=0
        for i, debris in enumerate(debris_list):
            inst_dist = float(np.linalg.norm(state_sat.r - states_deb[i].r))
            rec = analysis.get(i, {"tca": None, "miss": None, "prob": 0.0, "rel_vel": 0.0, "flag": False})
            results.append(
                {
                    "step": 0,
                    "step_time": current_time,
                    "debris_id": getattr(debris, "name", f"debris_{i}"),
                    "distance": inst_dist,
                    "tca": rec["tca"],
                    "miss_distance": rec["miss"],
                    "inside_horizon": (rec["tca"] is not None and 0 <= rec["tca"] <= horizon),
                    "relative_velocity": rec["rel_vel"],
                    "probability": rec["prob"],
                    "risk": rec["prob"],
                    "is_high_risk": rec["flag"],
                }
            )

        effective_steps = int(max(1, np.floor(horizon / dt)))

        for step in range(1, effective_steps + 1):
            state_sat = self.solver.step(state_sat, dt)
            for i in range(len(debris_list)):
                states_deb[i] = self.solver.step(states_deb[i], dt)

            current_time = step * dt
            positions_sat.append(tuple(state_sat.r))
            for i in range(len(debris_list)):
                positions_debris[i].append(tuple(states_deb[i].r))

            for i, debris in enumerate(debris_list):
                inst_dist = float(np.linalg.norm(state_sat.r - states_deb[i].r))
                rec = analysis.get(i, {"tca": None, "miss": None, "prob": 0.0, "rel_vel": 0.0, "flag": False})
                results.append(
                    {
                        "step": step,
                        "step_time": current_time,
                        "debris_id": getattr(debris, "name", f"debris_{i}"),
                        "distance": inst_dist,
                        "tca": rec["tca"],
                        "miss_distance": rec["miss"],
                        "inside_horizon": (rec["tca"] is not None and 0 <= rec["tca"] <= horizon),
                        "relative_velocity": rec["rel_vel"],
                        "probability": rec["prob"],
                        "risk": rec["prob"],
                        "is_high_risk": rec["flag"],
                    }
                )

        # Summary
        try:
            min_miss = min((r["miss_distance"] for r in results if r.get("inside_horizon")), default=float("inf"))
        except Exception:
            min_miss = min((r.get("miss_distance", float("inf")) for r in results), default=float("inf"))

        max_prob = max((r.get("probability", 0.0) for r in results), default=0.0)
        max_risk = max((r.get("risk", 0.0) for r in results), default=0.0)

        escalate = (min_miss < esc_thr) or (max_prob > risk_thr)

        summary = {
            "min_miss_distance": float(min_miss),
            "max_probability": float(max_prob),
            "max_risk": float(max_risk),
            "escalate": bool(escalate),
        }

        return {
            "screening": results,
            "summary": summary,
            "positions_sat": positions_sat,
            "positions_debris": positions_debris,
        }

    def _compute_risk(self, probability, miss_distance, rel_velocity):
        return float(np.clip(probability, 0.0, 1.0))

    def get_avoidance_suggestion(
        self,
        satellite,
        debris,
        delta_v_mag=AVOIDANCE_DELTA_V,
        duration: float = 600.0,
        burn_time_s: float = 0.0,
    ):
        """
        Compute a physics-verified avoidance delta-v vector (m/s, ECI) using
        Engine-2 RK45 RTN optimization (replaces the legacy geometric cross-product heuristic).
        """
        from src.physics.avoidance import optimize_avoidance_maneuver
        from src.physics.entity import Entity

        def _ensure_ent(obj) -> Entity:
            if isinstance(obj, Entity):
                return obj
            return Entity(
                position=np.asarray(getattr(obj, "position"), dtype=float),
                velocity=np.asarray(getattr(obj, "velocity"), dtype=float),
                ballistic_coeff=float(
                    getattr(obj, "ballistic_coeff", getattr(settings, "DEFAULT_BALLISTIC_COEFF", 50.0))
                ),
                cov_pos=getattr(obj, "cov_pos", None),
                cov_vel=getattr(obj, "cov_vel", None),
            )

        plan = optimize_avoidance_maneuver(
            satellite=_ensure_ent(satellite),
            debris=_ensure_ent(debris),
            duration=float(duration),
            delta_v_ms=float(delta_v_mag),
            burn_time_s=float(burn_time_s),
        )
        return np.asarray(plan["recommended"]["delta_v_eci_ms"], dtype=float)
