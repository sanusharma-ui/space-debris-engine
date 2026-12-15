from fastapi.testclient import TestClient

from src.api.app import app
from src.config import settings
from src.engine.risk_filter import shortlist


def test_api_rejects_invalid_timestep_and_mode():
    client = TestClient(app)
    assert client.post('/simulate/', json={'dt': 0}).status_code == 422
    assert client.post('/simulate/', json={'mode': 'typo'}).status_code == 422


def test_run_horizon_is_request_scoped():
    client = TestClient(app)
    payload = client.get('/simulate/presets/manual-leo').json()
    original = settings.LOOKAHEAD_SEC
    payload.update(lookahead=5, dt=2, mode='engine1')
    result = client.post('/simulate/', json=payload)
    assert result.status_code == 200
    assert result.json()['meta']['lookahead'] == 5
    assert settings.LOOKAHEAD_SEC == original


def test_close_candidate_is_shortlisted_even_with_tiny_heuristic():
    from src.engine.engine1 import Engine1
    from src.physics.entity import Entity
    sat = Entity([7e6, 0, 0], [0, 7546, 0])
    debris = Entity([7e6 + 5000, 0, 0], [0, 7546, 0])
    debris.name = 'candidate'
    result = Engine1().run(sat, [debris], dt=1, steps=1, horizon=1)
    assert shortlist(result['screening'])


def test_real_tle_blocks_path_traversal():
    client = TestClient(app)
    resp = client.post(
        '/simulate/real-tle',
        json={
            'satellite_norad_id': 25544,
            'debris_source': 'backend',
            'debris_file': '../../Windows/win.ini',
        },
    )
    assert resp.status_code == 400


def test_auto_mode_runs_engine2_confirmations():
    client = TestClient(app)
    payload = client.get('/simulate/presets/manual-leo').json()
    payload.update(mode='auto', lookahead=120, dt=2)
    resp = client.post('/simulate/', json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body['shortlist']
    assert body['confirmations']
    assert body['confirmations'][0]['miss_distance'] >= 0.0
    assert body['top_conjunctions']


def test_avoidance_and_monte_carlo_endpoints():
    client = TestClient(app)
    preset = client.get('/simulate/presets/manual-leo').json()

    av_resp = client.post(
        '/simulate/avoidance',
        json={
            'sat_pos': preset['sat_pos'],
            'sat_vel': preset['sat_vel'],
            'debris_states': preset['debris_states'],
            'lookahead': 300,
            'delta_v_ms': 0.5,
            'burn_time_s': 0.0,
        },
    )
    assert av_resp.status_code == 200
    av = av_resp.json()
    assert av['verified'] is True
    assert av['recommended']['miss_distance_m'] > av['nominal']['miss_distance_m']

    mc_resp = client.post(
        '/simulate/monte-carlo',
        json={
            'sat_pos': preset['sat_pos'],
            'sat_vel': preset['sat_vel'],
            'debris_states': preset['debris_states'],
            'lookahead': 60,
            'dt': 5.0,
            'num_simulations': 10,
            'seed': 42,
        },
    )
    assert mc_resp.status_code == 200
    mc = mc_resp.json()
    assert mc['num_simulations'] == 10
    assert 'p50' in mc['miss_distance_percentiles']
    assert mc['histogram']


def test_live_catalog_hoots_filter_and_live_scan_endpoint(monkeypatch):
    from src.data.live_catalog import filter_by_orbital_shell, parse_tle_catalog
    import src.data.live_catalog as live_mod

    sample_tle_text = "\n".join([
        "ISS (ZARYA)",
        "1 25544U 98067A   25001.50000000  .00016717  00000+0  30000-3 0  9995",
        "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815350489123",
        "COSMOS 1408 DEB",
        "1 49863U 82092C   25001.50000000  .00025000  00000+0  40000-3 0  9991",
        "2 49863  82.5600 247.4627 0020000 130.0000 325.1000 15.35000000100001",
        "GEO SATELLITE",
        "1 99999U 20001A   25001.50000000  .00000000  00000+0  00000+0 0  9999",
        "2 99999   0.0500 100.0000 0002000  50.0000 120.0000  1.00270000010002",
    ])
    records = parse_tle_catalog(sample_tle_text, source_group="cosmos-1408-debris")
    assert len(records) == 3

    target = records[0]
    selected, fmeta = filter_by_orbital_shell(target, records, altitude_buffer_km=150.0, max_debris=10)
    # Only COSMOS 1408 DEB overlaps ISS shell (~420 km); GEO satellite (~35,786 km) has huge gap
    assert selected[0]["norad_id"] == 49863
    assert fmeta["total_unique_catalog_objects"] == 2

    def fake_fetch_package(**kwargs):
        return {
            "target": target,
            "debris": [records[1]],
            "live_meta": {
                "fetched_at_utc": "2025-01-01T12:00:00+00:00",
                "freshness": "live_network",
                "force_refresh": True,
                "groups_requested": ["cosmos-1408-debris"],
                "group_reports": [{"group": "cosmos-1408-debris", "count": 2, "freshness": "live_network"}],
                "failed_groups": [],
                "filter": fmeta,
                "screened_norad_ids": [49863],
            },
        }

    monkeypatch.setattr(live_mod, "fetch_live_scan_package", fake_fetch_package)

    client = TestClient(app)
    # Zero-config one-click live scan works with empty JSON body!
    resp = client.post('/simulate/live-scan', json={'lookahead': 600, 'compute_avoidance': True})
    assert resp.status_code == 200
    body = resp.json()
    assert body['live_meta']['freshness'] == 'live_network'
    assert body['live_meta']['screened_norad_ids'] == [49863]
    assert body['target']['norad_id'] == 25544
    assert 'latitude_deg' in body['target']['geodetic']
    assert body['top_conjunctions']
    assert body['confirmations']
    assert body['avoidance']['verified'] is True
    assert body['trajectories']['satellite']

    groups_resp = client.get('/simulate/live-catalog/groups')
    assert groups_resp.status_code == 200
    assert 'cosmos-1408-debris' in groups_resp.json()['groups']
