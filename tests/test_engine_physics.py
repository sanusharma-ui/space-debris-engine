import numpy as np
import pytest

from src.config.settings import GM, RE, J2, J3, J4
from src.physics.forces import J2Perturbation, J3Perturbation, J4Perturbation, NewtonianGravity
from src.physics.state import State
from src.physics.solver_rk45 import RK45Solver
from src.physics.cw_relative import cw_time_of_closest_approach


@pytest.mark.parametrize("model,degree,coefficient", [(J2Perturbation, 2, J2), (J3Perturbation, 3, J3), (J4Perturbation, 4, J4)])
def test_zonal_acceleration_matches_potential_gradient(model, degree, coefficient):
    position = np.array([6.4e6, 1.2e6, 2.1e6])
    def potential(r):
        radius = np.linalg.norm(r)
        s = r[2] / radius
        p = {2: (3*s*s-1)/2, 3: (5*s**3-3*s)/2, 4: (35*s**4-30*s*s+3)/8}[degree]
        return GM * coefficient * RE**degree * p / radius**(degree+1)
    h = 10.0
    expected = np.array([-(potential(position + np.eye(3)[i]*h) - potential(position - np.eye(3)[i]*h))/(2*h) for i in range(3)])
    actual = model().acceleration(State(position, np.zeros(3)))
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=1e-14)


def test_rk45_circular_orbit_against_analytic_solution():
    radius = 7e6
    n = np.sqrt(GM / radius**3)
    state = State([radius, 0, 0], [0, n*radius, 0])
    elapsed = 600.0
    result = RK45Solver(NewtonianGravity(), rtol=1e-11, atol=1e-10, dt_max=30).step(state, elapsed)
    expected = radius*np.array([np.cos(n*elapsed), np.sin(n*elapsed), 0])
    np.testing.assert_allclose(result.r, expected, atol=1e-3, rtol=0)


def test_rk45_rejects_unachievable_tolerance():
    state = State([7e6, 0, 0], [0, 7500, 0])
    solver = RK45Solver(NewtonianGravity(), rtol=1e-16, atol=1e-16, dt_min=100, dt_max=100)
    with pytest.raises(RuntimeError, match="tolerance"):
        solver.step(state, 100)


def test_cw_preserves_initial_inertial_relative_velocity():
    radius = 7e6
    speed = np.sqrt(GM / radius)
    sat = np.array([radius, 0., 0.])
    vel = np.array([0., speed, 0.])
    relative_position = np.array([100., 0., 0.])
    relative_velocity = np.array([2., 3., 0.])
    t, distance, position, velocity = cw_time_of_closest_approach(sat, vel, sat + relative_position, vel + relative_velocity, horizon=10)
    assert t == 0
    np.testing.assert_allclose(position, relative_position, atol=1e-8)
    np.testing.assert_allclose(velocity, relative_velocity, atol=1e-8)


def test_engine2_rejects_invalid_duration_and_timestep():
    from src.engine.engine2 import Engine2
    from src.physics.entity import Entity
    with pytest.raises(ValueError):
        Engine2(dt=0)
    entity = Entity([7e6, 0, 0], [0, 7500, 0])
    with pytest.raises(ValueError):
        Engine2().run(entity, entity, 0)


def test_encounter_plane_probability_matches_centered_isotropic_gaussian():
    from src.physics.chan_probability import chan_collision_probability
    sigma, radius = 100.0, 6.0
    p = chan_collision_probability(np.zeros(3), np.array([0., 0., 100.]), np.eye(3) * sigma**2, radius)
    expected = 1 - np.exp(-radius**2 / (2 * sigma**2))
    assert p == pytest.approx(expected, rel=1e-5)
    with pytest.raises(ValueError, match="undefined"):
        chan_collision_probability(np.zeros(3), np.zeros(3), np.eye(3), radius)


def test_sgp4_screening_searches_only_future_and_includes_endpoint(monkeypatch):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    import src.engine.engine1 as module
    epoch = datetime(2020, 1, 1, tzinfo=timezone.utc)
    sat = SimpleNamespace(tle1='1', tle2='2', satrec='sat', epoch_utc=epoch)
    debris = SimpleNamespace(tle1='1', tle2='2', satrec='debris', name='d')
    def propagate(record, when):
        t = (when - epoch).total_seconds()
        # A past minimum at -10 s must not hide the future endpoint at +5 s.
        x = 0.0 if record == 'sat' else (t + 10.0)
        return SimpleNamespace(r_m=np.array([x, 0., 0.]), v_ms=np.zeros(3))
    monkeypatch.setattr(module, 'propagate_teme_m', propagate)
    result = module.Engine1()._run_sgp4_screening(sat, [debris], horizon=5)
    record = result['screening'][0]
    assert record['tca'] == 0.0
    assert record['inside_horizon']
    assert result['screening'][-1]['step_time'] == 5.0


def test_engine2_finds_interior_encounter_with_finite_probability():
    from datetime import datetime, timezone
    from src.engine.engine2 import Engine2
    from src.physics.entity import Entity
    sat = Entity([7e6, 0, 0], [0, 7546, 0])
    debris = Entity([7e6 + 100, 20, 0], [-10, 7546, 0])
    sat.epoch_utc = debris.epoch_utc = datetime(2020, 1, 1, tzinfo=timezone.utc)
    result = Engine2(dt=2, enable_drag=False, enable_srp=False, enable_third_body=False).run(sat, debris, 20)
    assert result['closest_time'] == pytest.approx(10, abs=0.1)
    assert result['miss_distance'] == pytest.approx(20, abs=0.2)
    assert 0 < result['collision_probability'] < 1


def test_covariance_cw_identity_at_t0_and_rotates_hill_frame():
    from src.physics.covariance import propagate_covariance_cw

    r0 = 7_000_000.0
    n = np.sqrt(GM / (r0 ** 3))
    r_sat = np.array([r0, 0.0, 0.0])
    v_sat = np.array([0.0, n * r0, 0.0])

    P_pos0 = np.diag([100.0 ** 2, 400.0 ** 2, 200.0 ** 2])
    P_vel0 = np.diag([0.05 ** 2, 0.1 ** 2, 0.05 ** 2])

    # At dt=0, Coriolis forward and inverse transforms must cancel identically
    P_pos_zero, P_vel_zero, _ = propagate_covariance_cw(r_sat, v_sat, P_pos0, P_vel0, dt=0.0)
    np.testing.assert_allclose(P_pos_zero, P_pos0, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(P_vel_zero, P_vel0, rtol=1e-9, atol=1e-9)

    # At quarter orbit (90 deg rotation around Z), radial axis er(t) aligns with +Y
    # and along-track axis et(t) aligns with -X, so along-track variance growth appears along X
    quarter_orbit = (0.5 * np.pi) / n
    P_pos_q, _, _ = propagate_covariance_cw(
        r_sat, v_sat, np.diag([10.0 ** 2, 500.0 ** 2, 10.0 ** 2]), np.eye(3) * 1e-8, dt=quarter_orbit
    )
    # Initial large along-track variance (500^2) stays along-track in Hill frame, which is now X in ECI
    assert P_pos_q[0, 0] > P_pos_q[1, 1]


def test_collision_probability_uses_chan_even_within_hard_body_radius():
    from src.physics.probability import collision_probability

    sigma = 100.0
    radius = 6.0
    p = collision_probability(
        miss_distance=2.0,
        cov_rel=np.eye(3) * (sigma ** 2),
        rel_pos=np.array([2.0, 0.0, 0.0]),
        rel_vel=np.array([0.0, 0.0, 1000.0]),
        collision_radius=radius,
    )
    assert 0.0 < p < 0.01


def test_engine2_catches_high_speed_head_on_encounter_accurately():
    from datetime import datetime, timezone
    from src.engine.engine2 import Engine2
    from src.physics.entity import Entity

    r0 = 6_800_000.0
    v_circ = np.sqrt(GM / r0)
    # Satellite moving +Y, debris counter-orbiting -Y (~15.3 km/s head-on closing speed!)
    # Placed ~153 km apart along Y (10s to TCA) with 50m radial separation
    sat = Entity([r0, 0.0, 0.0], [0.0, v_circ, 0.0])
    deb = Entity([r0 + 50.0, 2.0 * v_circ * 10.0, 0.0], [0.0, -v_circ, 0.0])
    sat.epoch_utc = deb.epoch_utc = datetime(2025, 1, 1, tzinfo=timezone.utc)

    # Even with coarse dt=5s (76 km/step!), velocity-aware stepping + Brent catches the 50m pass
    res = Engine2(dt=5.0, enable_drag=False, enable_srp=False, enable_third_body=False).run(sat, deb, 25.0)
    assert res["closest_time"] == pytest.approx(10.0, abs=0.2)
    assert res["miss_distance"] < 150.0
    assert res["encounter_type"] == "head-on"
    assert res["approach_angle_deg"] > 170.0
    assert res["miss_rtn_m"] is not None


def test_avoidance_optimizer_is_physics_verified_and_increases_miss():
    from datetime import datetime, timezone
    from src.engine.engine2 import Engine2
    from src.physics.avoidance import optimize_avoidance_maneuver
    from src.physics.entity import Entity

    r0 = 6_778_137.0
    v_circ = np.sqrt(GM / r0)
    # Construct a near-collision conjunction at t ~ 300 s (crossing / converging)
    sat = Entity([r0, 0.0, 0.0], [0.0, v_circ, 0.0])
    deb = Entity([r0 + 30.0, 150.0, 0.0], [-0.1, v_circ - 0.5, 0.0])
    sat.epoch_utc = deb.epoch_utc = datetime(2025, 1, 1, tzinfo=timezone.utc)

    plan = optimize_avoidance_maneuver(
        satellite=sat,
        debris=deb,
        duration=450.0,
        delta_v_ms=0.5,
        burn_time_s=0.0,
        dt=2.0,
        enable_drag=False,
        enable_srp=False,
        enable_third_body=False,
    )

    assert plan["verified"] is True
    rec = plan["recommended"]
    assert rec["perigee_safe"] is True
    assert rec["miss_distance_m"] > plan["nominal"]["miss_distance_m"]
    assert rec["miss_gain_m"] > 10.0
    assert len(plan["candidates"]) >= 6

    # Independent re-verification with Engine2 must match recommended miss distance exactly
    dv_eci = np.array(rec["delta_v_eci_ms"], dtype=float)
    assert np.linalg.norm(dv_eci) == pytest.approx(0.5, rel=1e-6)
    sat_post = Entity(sat.position.copy(), sat.velocity + dv_eci)
    sat_post.epoch_utc = sat.epoch_utc
    verify = Engine2(dt=2.0, enable_drag=False, enable_srp=False, enable_third_body=False).run(
        sat_post, deb, 450.0
    )
    assert verify["miss_distance"] == pytest.approx(rec["miss_distance_m"], abs=1e-2)


def test_sgp4_vectorized_matches_scalar_and_geodetic_is_valid():
    from datetime import datetime, timezone
    from src.propagation.sgp4_propagator import (
        orbital_elements_from_state,
        propagate_teme_array_m,
        propagate_teme_m,
        satrec_from_tle,
        teme_to_geodetic,
    )

    tle1 = "1 25544U 98067A   25001.50000000  .00016717  00000+0  30000-3 0  9995"
    tle2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815350489123"
    sat = satrec_from_tle(tle1, tle2)
    t0 = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    offsets = np.array([0.0, 30.0, 120.0, 600.0])

    r_arr, v_arr, errs = propagate_teme_array_m(sat, t0, offsets)
    assert np.all(errs == 0)
    for idx, dt_s in enumerate(offsets):
        from datetime import timedelta
        st = propagate_teme_m(sat, t0 + timedelta(seconds=float(dt_s)))
        np.testing.assert_allclose(r_arr[idx], st.r_m, atol=1e-6)
        np.testing.assert_allclose(v_arr[idx], st.v_ms, atol=1e-6)

    elems = orbital_elements_from_state(r_arr[0], v_arr[0])
    assert 350.0 < elems["altitude_km"] < 460.0
    assert 50.0 < elems["inclination_deg"] < 53.0
    assert 88.0 < elems["period_min"] < 96.0

    geo = teme_to_geodetic(r_arr[0], t0)
    assert -55.0 <= geo["latitude_deg"] <= 55.0
    assert -180.0 <= geo["longitude_deg"] <= 180.0
    assert 350.0 < geo["altitude_km"] < 460.0
