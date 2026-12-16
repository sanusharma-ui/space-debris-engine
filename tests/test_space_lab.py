from datetime import datetime, timezone
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.physics.forces import AtmosphericDrag
from src.physics.state import State
from src.space.missions import compute_deep_space_telemetry, get_all_missions
from src.space.weather import (
    clear_weather_cache,
    kp_to_noaa_g_scale,
    thermospheric_drag_multiplier,
)


def test_thermospheric_drag_multiplier_scales_atmospheric_drag():
    quiet = thermospheric_drag_multiplier(f107_sfu=120.0, kp_index=2.0)
    assert quiet["drag_density_scale"] == pytest.approx(1.0, abs=1e-3)
    assert quiet["impact_level"] == "NOMINAL"

    storm = thermospheric_drag_multiplier(f107_sfu=220.0, kp_index=8.0)
    assert storm["drag_density_scale"] > 3.0
    assert storm["impact_level"] == "SEVERE_DRAG_ELEVATION"

    assert kp_to_noaa_g_scale(8.3)[0] == "G4"
    assert kp_to_noaa_g_scale(5.0)[0] == "G1"
    assert kp_to_noaa_g_scale(2.0)[0] == "G0"

    state = State([6_778_137.0, 0.0, 0.0], [0.0, 7660.0, 0.0])
    a_base = AtmosphericDrag(50.0, density_scale=1.0).acceleration(state)
    a_storm = AtmosphericDrag(50.0, density_scale=2.5).acceleration(state)
    np.testing.assert_allclose(a_storm, 2.5 * a_base, rtol=1e-12)


def test_space_weather_endpoint_parses_noaa_swpc_and_handles_offline(monkeypatch):
    import src.space.weather as weather_mod

    clear_weather_cache()

    def fake_get_json(url, timeout=8.0):
        if "planetary-k-index" in url:
            return [
                ["time_tag", "Kp", "a_running", "station_count"],
                ["2026-12-15 18:00:00.000", "3.00", "15", "8"],
                ["2026-12-15 21:00:00.000", "6.33", "94", "8"],
            ]
        if "10cm-flux" in url:
            return {"Flux": "185", "TimeStamp": "2026-12-15 20:00:00"}
        if "solar-wind-speed" in url:
            return {"WindSpeed": "612", "TimeStamp": "2026-12-15 21:10:00"}
        if "noaa-scales" in url:
            return {
                "0": {
                    "R": {"Scale": "1", "Text": "minor"},
                    "S": {"Scale": "0", "Text": "none"},
                    "G": {"Scale": "2", "Text": "moderate"},
                }
            }
        raise RuntimeError("unexpected url")

    monkeypatch.setattr(weather_mod, "_get_json", fake_get_json)

    client = TestClient(app)
    resp = client.get("/space/weather?force_refresh=true")
    assert resp.status_code == 200
    body = resp.json()
    assert body["freshness"] == "live_network"
    assert body["kp_index"] == pytest.approx(6.33, abs=0.01)
    assert body["geomagnetic_scale"] == "G2"
    assert body["solar_flux_f107_sfu"] == pytest.approx(185.0)
    assert body["solar_wind_kms"] == pytest.approx(612.0)
    assert body["leo_drag_model"]["drag_density_scale"] > 2.0

    # Offline fallback must honestly report fallback_quiet_baseline
    clear_weather_cache()
    monkeypatch.setattr(weather_mod, "_get_json", lambda url, timeout=8.0: (_ for _ in ()).throw(RuntimeError("offline")))
    resp_off = client.get("/space/weather?force_refresh=true")
    assert resp_off.status_code == 200
    body_off = resp_off.json()
    assert body_off["freshness"] == "fallback_quiet_baseline"
    assert body_off["leo_drag_model"]["drag_density_scale"] == pytest.approx(1.0, abs=1e-3)


def test_voyager_and_deep_space_missions_telemetry():
    epoch = datetime(2026, 12, 16, 0, 0, 0, tzinfo=timezone.utc)
    v1 = compute_deep_space_telemetry("voyager-1", now_utc=epoch, use_horizons=False)
    v2 = compute_deep_space_telemetry("voyager-2", now_utc=epoch, use_horizons=False)

    # Voyager 1 should be near ~173 AU (~24h light time) in late 2026
    assert 170.0 < v1["telemetry"]["sun_distance_au"] < 178.0
    assert abs(v1["telemetry"]["earth_distance_au"] - v1["telemetry"]["sun_distance_au"]) <= 1.03
    assert v1["telemetry"]["one_way_light_time_s"] > 80_000
    assert v1["telemetry"]["earth_distance_au"] > v2["telemetry"]["earth_distance_au"]

    bundle = get_all_missions(now_utc=epoch, use_horizons=False, include_iss=False)
    ids = {m["id"] for m in bundle["missions"]}
    assert {"voyager-1", "voyager-2", "new-horizons", "jwst", "parker-solar-probe"} <= ids

    client = TestClient(app)
    r = client.get("/space/missions?include_iss=false")
    assert r.status_code == 200
    assert len(r.json()["missions"]) == 5

    r_v1 = client.get("/space/missions/voyager-1?use_horizons=false")
    assert r_v1.status_code == 200
    assert r_v1.json()["name"] == "Voyager 1"

    r_missing = client.get("/space/missions/apollo-99")
    assert r_missing.status_code == 404


def test_iss_ground_track_endpoint(monkeypatch):
    import src.data.live_catalog as live_mod

    now = datetime.now(timezone.utc)
    yr2 = now.year % 100
    doy = now.timetuple().tm_yday
    epoch_field = f"{yr2:02d}{doy:03d}.50000000"

    fake_iss_rec = {
        "norad_id": 25544,
        "name": "ISS (ZARYA)",
        "tle1": f"1 25544U 98067A   {epoch_field}  .00016717  00000+0  30000-3 0  9995",
        "tle2": "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815350489123",
        "tle_epoch_utc": now.isoformat(),
        "tle_age_hours": 1.0,
        "freshness": "live_network",
    }
    monkeypatch.setattr(live_mod, "fetch_live_target_tle", lambda *a, **kw: fake_iss_rec)

    client = TestClient(app)
    resp = client.get("/space/iss?track_minutes=90&track_points=30")
    assert resp.status_code == 200
    body = resp.json()
    assert body["norad_id"] == 25544
    assert len(body["ground_track"]) == 30
    assert 350.0 < body["geodetic"]["altitude_km"] < 460.0


def test_space_events_and_overview_endpoints(monkeypatch):
    import src.space.events as events_mod
    import src.space.weather as weather_mod

    events_mod.clear_events_cache()
    clear_weather_cache()

    monkeypatch.setattr(
        events_mod,
        "fetch_upcoming_launches",
        lambda **kw: {
            "source": "Launch Library 2",
            "freshness": "live_network",
            "count": 1,
            "items": [{"id": "l1", "name": "Falcon 9 | Starlink", "provider": "SpaceX", "status": "Go"}],
        },
    )
    monkeypatch.setattr(
        events_mod,
        "fetch_upcoming_space_events",
        lambda **kw: {
            "source": "Launch Library 2 Events",
            "freshness": "live_network",
            "count": 1,
            "items": [{"id": 1, "name": "ISS Spacewalk EVA-92", "type": "EVA"}],
        },
    )
    monkeypatch.setattr(
        events_mod,
        "fetch_near_earth_asteroids",
        lambda **kw: {
            "source": "NASA NeoWs",
            "freshness": "live_network",
            "total_detected": 1,
            "hazardous_count": 0,
            "items": [{"id": "a1", "name": "(2026 XY1)", "miss_distance_km": 420000.0, "is_potentially_hazardous": False}],
        },
    )
    monkeypatch.setattr(
        events_mod,
        "fetch_apod",
        lambda **kw: {
            "source": "NASA APOD",
            "freshness": "live_network",
            "title": "Carina Nebula",
            "media_type": "image",
            "url": "https://apod.nasa.gov/example.jpg",
        },
    )
    monkeypatch.setattr(
        weather_mod,
        "_get_json",
        lambda url, timeout=8.0: (_ for _ in ()).throw(RuntimeError("offline-test")),
    )

    client = TestClient(app)
    ev = client.get("/space/events")
    assert ev.status_code == 200
    ev_body = ev.json()
    assert ev_body["launches"]["count"] == 1
    assert ev_body["events"]["count"] == 1
    assert ev_body["asteroids"]["total_detected"] == 1
    assert ev_body["apod"]["title"] == "Carina Nebula"

    ov = client.get("/space/overview?include_iss=false")
    assert ov.status_code == 200
    ov_body = ov.json()
    assert ov_body["weather"]["leo_drag_model"]["drag_density_scale"] == pytest.approx(1.0, abs=1e-3)
    assert len(ov_body["missions"]["missions"]) == 5
    assert ov_body["events"]["launches"]["count"] == 1
    assert "dsn" in ov_body


def test_dsn_xml_parser_and_endpoint(monkeypatch):
    import src.space.dsn as dsn_mod

    dsn_mod.clear_dsn_cache()
    sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <dsn>
      <station name="cdscc" friendlyName="Canberra" timeUTC="1700000000000"/>
      <dish name="DSS43" azimuthAngle="142.5" elevationAngle="48.2" windSpeed="12.0" activity="Receiving">
        <downSignal active="true" signalType="data" dataRate="160" frequency="8420432097" power="-158.3" spacecraft="VGR2" spacecraftId="32"/>
        <upSignal active="true" signalType="data" frequency="7175000000" power="18.0" spacecraft="VGR2"/>
        <target name="VGR2" id="32" uplegRange="21000000000" downlegRange="21000000000" rtlt="140000"/>
      </dish>
      <station name="mdscc" friendlyName="Madrid" timeUTC="1700000000000"/>
      <dish name="DSS63" azimuthAngle="210.0" elevationAngle="61.0" windSpeed="5.0" activity="Receiving">
        <downSignal active="true" signalType="data" dataRate="28000000" frequency="26000000000" power="-112.0" spacecraft="JWST" spacecraftId="170"/>
        <target name="JWST" id="170" uplegRange="1500000" downlegRange="1500000" rtlt="10.0"/>
      </dish>
    </dsn>"""

    parsed = dsn_mod.parse_dsn_xml(sample_xml)
    assert parsed["total_stations"] == 2
    assert parsed["active_link_count"] == 2
    vgr_link = parsed["active_links"][0]
    assert vgr_link["spacecraft_name"] == "Voyager 2"
    assert vgr_link["dish"] == "DSS43"
    assert vgr_link["band"] == "X-Band"
    assert vgr_link["data_rate_str"] == "160 bps"
    assert vgr_link["direction"] == "TX + RX"

    class FakeResp:
        text = sample_xml
        def raise_for_status(self):
            return None

    monkeypatch.setattr(dsn_mod.requests, "get", lambda *a, **kw: FakeResp())
    client = TestClient(app)
    resp = client.get("/space/dsn?force_refresh=true")
    assert resp.status_code == 200
    assert resp.json()["active_link_count"] == 2


def test_b_plane_projection_in_engine2_and_avoidance():
    from src.physics.avoidance import optimize_avoidance_maneuver
    from src.physics.entity import Entity
    from src.config.settings import GM

    r0 = 6_778_137.0
    v_circ = np.sqrt(GM / r0)
    sat = Entity([r0, 0.0, 0.0], [0.0, v_circ, 0.0])
    deb = Entity([r0 + 30.0, 150.0, 0.0], [-0.1, v_circ - 0.5, 0.0])
    sat.epoch_utc = deb.epoch_utc = datetime(2026, 12, 16, tzinfo=timezone.utc)

    plan = optimize_avoidance_maneuver(
        sat, deb, duration=400.0, delta_v_ms=0.5, dt=2.0,
        enable_drag=False, enable_srp=False, enable_third_body=False,
    )
    nom_bp = plan["nominal"]["b_plane"]
    rec_bp = plan["recommended"]["b_plane"]
    assert nom_bp is not None
    assert rec_bp is not None
    assert nom_bp["sigma_major_m"] >= nom_bp["sigma_minor_m"] > 0
    assert rec_bp["miss_2d_m"] > nom_bp["miss_2d_m"]


def test_overhead_pass_predictor_computes_real_iss_passes(monkeypatch):
    import src.data.live_catalog as live_mod

    now = datetime.now(timezone.utc)
    yr2 = now.year % 100
    doy = now.timetuple().tm_yday
    epoch_field = f"{yr2:02d}{doy:03d}.50000000"

    fake_iss_rec = {
        "norad_id": 25544,
        "name": "ISS (ZARYA)",
        "tle1": f"1 25544U 98067A   {epoch_field}  .00016717  00000+0  30000-3 0  9995",
        "tle2": "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815350489123",
        "tle_epoch_utc": now.isoformat(),
        "tle_age_hours": 1.0,
        "freshness": "live_network",
    }
    monkeypatch.setattr(live_mod, "fetch_live_target_tle", lambda *a, **kw: fake_iss_rec)

    client = TestClient(app)
    resp = client.get("/space/passes?lat=28.6139&lon=77.2090&norad_id=25544&hours=48&min_elevation=10")
    assert resp.status_code == 200
    body = resp.json()
    assert body["satellite"]["norad_id"] == 25544
    assert body["total_passes"] >= 2
    first = body["passes"][0]
    assert first["max_elevation_deg"] >= 10.0
    assert first["visibility"] in {"VISIBLE", "DAYLIGHT", "ECLIPSED"}
    assert len(first["sky_arc"]) >= 2


def test_solar_system_orrery_and_sub_solar_endpoint():
    client = TestClient(app)
    resp = client.get("/space/orrery")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["planets"]) == 8
    earth = next(p for p in body["planets"] if p["id"] == "earth")
    assert 0.98 < earth["sun_distance_au"] < 1.02
    assert earth["earth_distance_au"] == 0.0

    sc_ids = {s["id"] for s in body["spacecraft"]}
    assert {"voyager-1", "voyager-2", "new-horizons", "jwst", "parker-solar-probe"} <= sc_ids

    ss = body["sub_solar_earth"]
    assert -23.6 <= ss["latitude_deg"] <= 23.6
    assert -180.0 <= ss["longitude_deg"] <= 180.0


def test_orbital_decay_and_leo_congestion_endpoints(monkeypatch):
    import src.space.congestion as cong_mod

    client = TestClient(app)
    quiet = client.get("/space/decay?altitude_km=400&ballistic_coeff=50&drag_density_scale=1.0").json()
    storm = client.get("/space/decay?altitude_km=400&ballistic_coeff=50&drag_density_scale=2.5").json()
    high = client.get("/space/decay?altitude_km=750&ballistic_coeff=50&drag_density_scale=1.0").json()

    assert quiet["lifetime_days"] > storm["lifetime_days"] > 0
    assert high["lifetime_years"] > quiet["lifetime_years"]

    fake_records = [
        {"norad_id": 25544, "name": "ISS", "source_group": "stations", "perigee_alt_km": 415.0, "apogee_alt_km": 422.0, "inclination_deg": 51.64, "eccentricity": 0.0005},
        {"norad_id": 49863, "name": "COSMOS 1408 DEB", "source_group": "cosmos-1408-debris", "perigee_alt_km": 470.0, "apogee_alt_km": 500.0, "inclination_deg": 82.5, "eccentricity": 0.002},
        {"norad_id": 31114, "name": "FENGYUN 1C DEB", "source_group": "1999-025", "perigee_alt_km": 810.0, "apogee_alt_km": 860.0, "inclination_deg": 98.9, "eccentricity": 0.004},
    ]
    monkeypatch.setattr(
        cong_mod,
        "fetch_live_group",
        lambda g, **kw: ([r for r in fake_records if r["source_group"] == g], {"group": g}),
    )

    resp = client.get("/space/congestion")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_leo_objects"] == 3
    assert len(body["scatter_points"]) == 3
    assert body["peak_shell"]["count"] >= 1


def test_trade_space_and_ccsds_cdm_endpoints():
    client = TestClient(app)
    preset = client.get("/simulate/presets/manual-leo").json()

    ts_resp = client.post(
        "/simulate/trade-space",
        json={
            "sat_pos": preset["sat_pos"],
            "sat_vel": preset["sat_vel"],
            "debris_states": preset["debris_states"],
            "lookahead": 300.0,
            "delta_v_ms": 0.5,
            "n_points": 4,
            "enable_drag": False,
        },
    )
    assert ts_resp.status_code == 200
    ts = ts_resp.json()
    assert len(ts["points"]) >= 3
    assert ts["optimal_point"]["best_miss_m"] > ts["nominal_miss_m"]

    cdm_resp = client.post(
        "/simulate/cdm",
        json={
            "object1_name": "ISS (ZARYA)",
            "object1_norad": 25544,
            "object2_name": "COSMOS 1408 DEB",
            "object2_norad": 49863,
            "tca_utc": "2026-12-16T20:00:00Z",
            "miss_distance_m": 412.5,
            "relative_speed_ms": 13450.2,
            "miss_rtn_m": {"radial": 120.0, "along_track": -380.0, "cross_track": 95.0},
            "collision_probability": 2.4e-5,
        },
    )
    assert cdm_resp.status_code == 200
    kvn = cdm_resp.json()["kvn"]
    assert "CCSDS_CDM_VERS = 1.0" in kvn
    assert "MISS_DISTANCE = 412.500 [m]" in kvn
    assert "OBJECT_NAME = COSMOS 1408 DEB" in kvn
