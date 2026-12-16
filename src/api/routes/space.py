from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query

from src.space.congestion import analyze_leo_congestion, estimate_orbital_lifetime
from src.space.dsn import fetch_dsn_live
from src.space.events import (
    fetch_all_space_events,
    fetch_apod,
    fetch_near_earth_asteroids,
    fetch_upcoming_launches,
    fetch_upcoming_space_events,
)
from src.space.missions import (
    fetch_iss_live_telemetry,
    get_all_missions,
    get_mission_by_id,
)
from src.space.orrery import compute_solar_system_orrery
from src.space.passes import PRESET_CITIES, predict_live_passes
from src.space.weather import fetch_space_weather

router = APIRouter()


@router.get("/weather")
def space_weather(force_refresh: bool = Query(default=False)) -> Dict[str, Any]:
    """
    Live NOAA SWPC solar & geomagnetic space weather + empirical LEO thermospheric
    drag multiplier (`leo_drag_model.drag_density_scale`).
    """
    return fetch_space_weather(force_refresh=force_refresh)


@router.get("/missions")
def space_missions(
    use_horizons: bool = Query(default=False, description="Cross-check Voyager/New Horizons via NASA JPL Horizons API"),
    include_iss: bool = Query(default=True, description="Include live ISS SGP4 telemetry and ground track"),
) -> Dict[str, Any]:
    """
    Live deep-space & iconic spacecraft telemetry (Voyager 1, Voyager 2,
    New Horizons, JWST, Parker Solar Probe, and live ISS).
    """
    return get_all_missions(use_horizons=use_horizons, include_iss=include_iss)


@router.get("/missions/{mission_id}")
def space_mission_detail(
    mission_id: str,
    use_horizons: bool = Query(default=True),
) -> Dict[str, Any]:
    """Detailed live telemetry for a single mission (e.g. voyager-1, voyager-2, jwst, iss)."""
    try:
        return get_mission_by_id(mission_id, use_horizons=use_horizons)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.get("/iss")
def iss_live(
    force_refresh: bool = Query(default=False),
    track_minutes: int = Query(default=92, ge=10, le=240),
    track_points: int = Query(default=60, ge=10, le=180),
) -> Dict[str, Any]:
    """Live ISS sub-satellite lat/lon/altitude, orbital elements, and future ground track."""
    try:
        return fetch_iss_live_telemetry(
            force_refresh=force_refresh,
            track_minutes=track_minutes,
            track_points=track_points,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"ISS telemetry unavailable: {exc}")


@router.get("/events")
def space_events(
    force_refresh: bool = Query(default=False),
    include_apod: bool = Query(default=True),
) -> Dict[str, Any]:
    """
    Aggregated live space events: upcoming rocket launches, spacewalks/dockings,
    Near-Earth Asteroids (NASA NeoWs), and NASA APOD.
    """
    return fetch_all_space_events(force_refresh=force_refresh, include_apod=include_apod)


@router.get("/launches")
def upcoming_launches(
    limit: int = Query(default=8, ge=1, le=20),
    force_refresh: bool = Query(default=False),
) -> Dict[str, Any]:
    try:
        return fetch_upcoming_launches(limit=limit, force_refresh=force_refresh)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Launches feed unavailable: {exc}")


@router.get("/asteroids")
def near_earth_asteroids(
    days: int = Query(default=5, ge=1, le=7),
    limit: int = Query(default=10, ge=1, le=30),
    force_refresh: bool = Query(default=False),
) -> Dict[str, Any]:
    try:
        return fetch_near_earth_asteroids(days=days, limit=limit, force_refresh=force_refresh)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"NASA NeoWs feed unavailable: {exc}")


@router.get("/apod")
def astronomy_picture_of_the_day(
    force_refresh: bool = Query(default=False),
) -> Dict[str, Any]:
    try:
        return fetch_apod(force_refresh=force_refresh)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"NASA APOD unavailable: {exc}")


@router.get("/dsn")
def nasa_dsn_live(force_refresh: bool = Query(default=False)) -> Dict[str, Any]:
    """
    Live NASA Deep Space Network (DSN) antenna links at Goldstone, Madrid,
    and Canberra (Voyager 1/2, JWST, Mars orbiters/rovers, etc.).
    """
    return fetch_dsn_live(force_refresh=force_refresh)


@router.get("/passes")
def overhead_passes(
    lat: float = Query(default=28.6139, ge=-90.0, le=90.0, description="Observer latitude in degrees"),
    lon: float = Query(default=77.2090, ge=-180.0, le=180.0, description="Observer longitude in degrees"),
    norad_id: int = Query(default=25544, gt=0, description="Target satellite NORAD ID (default 25544 = ISS)"),
    hours: float = Query(default=48.0, ge=1.0, le=96.0),
    min_elevation: float = Query(default=10.0, ge=0.0, le=80.0),
    force_refresh: bool = Query(default=False),
) -> Dict[str, Any]:
    """
    Predict upcoming overhead satellite passes and naked-eye visibility windows
    for any observer location on Earth using vectorized SGP4 + twilight/sunlight physics.
    """
    try:
        return predict_live_passes(
            lat_deg=lat,
            lon_deg=lon,
            norad_id=norad_id,
            hours=hours,
            min_elevation_deg=min_elevation,
            force_refresh=force_refresh,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Pass prediction failed: {exc}")


@router.get("/passes/cities")
def pass_preset_cities() -> Dict[str, Any]:
    return {"cities": PRESET_CITIES}


@router.get("/congestion")
def leo_congestion(
    force_refresh: bool = Query(default=False),
    max_points: int = Query(default=420, ge=50, le=1000),
) -> Dict[str, Any]:
    """
    NASA ODPO-style LEO Orbital Congestion & Kessler Shell analysis across live
    CelesTrak debris clouds (Altitude vs. Inclination scatter + 50 km shell histogram).
    """
    try:
        return analyze_leo_congestion(
            force_refresh=force_refresh,
            max_scatter_points=max_points,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"LEO congestion analysis failed: {exc}")


@router.get("/decay")
def orbital_decay_estimator(
    altitude_km: float = Query(default=420.0, ge=120.0, le=1200.0),
    ballistic_coeff: float = Query(default=50.0, ge=1.0, le=2000.0),
    drag_density_scale: float = Query(default=1.0, ge=0.25, le=6.0),
) -> Dict[str, Any]:
    """
    Physics-based LEO circular orbital decay lifetime estimator scaled by
    thermospheric space weather density.
    """
    return estimate_orbital_lifetime(
        altitude_km=altitude_km,
        ballistic_coeff=ballistic_coeff,
        drag_density_scale=drag_density_scale,
    )


@router.get("/orrery")
def solar_system_orrery(
    epoch_utc: str | None = Query(default=None, description="Optional ISO UTC timestamp for time-warp"),
) -> Dict[str, Any]:
    """
    Live heliocentric Solar System Orrery (all 8 planets via JPL Standish J2000
    Keplerian elements + Voyager 1/2, New Horizons, JWST, and Parker Solar Probe).
    """
    try:
        dt = datetime.fromisoformat(epoch_utc.replace("Z", "+00:00")) if epoch_utc else None
        return compute_solar_system_orrery(now_utc=dt)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid epoch_utc: {exc}")


@router.get("/overview")
def space_lab_overview(
    force_refresh: bool = Query(default=False),
    include_iss: bool = Query(default=True),
) -> Dict[str, Any]:
    """
    Single aggregated Space Lab endpoint returning live Space Weather (with LEO drag
    multiplier), Deep-Space Missions (Voyager 1/2, JWST, New Horizons, Parker, ISS),
    Live NASA Deep Space Network (DSN) links, Solar System Orrery, Upcoming Launches,
    Events, Asteroids, and APOD.
    """
    now = datetime.now(timezone.utc)
    tasks = {
        "weather": lambda: fetch_space_weather(force_refresh=force_refresh),
        "missions": lambda: get_all_missions(use_horizons=False, include_iss=include_iss),
        "events": lambda: fetch_all_space_events(force_refresh=force_refresh, include_apod=True),
        "dsn": lambda: fetch_dsn_live(force_refresh=force_refresh),
        "orrery": lambda: compute_solar_system_orrery(now_utc=now),
    }
    out: Dict[str, Any] = {"generated_at_utc": now.isoformat(), "errors": {}}

    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(fn): key for key, fn in tasks.items()}
        for fut, key in futs.items():
            try:
                out[key] = fut.result()
            except Exception as exc:
                out[key] = None
                out["errors"][key] = str(exc)

    return out
