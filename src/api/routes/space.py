from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query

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


@router.get("/overview")
def space_lab_overview(
    force_refresh: bool = Query(default=False),
    include_iss: bool = Query(default=True),
) -> Dict[str, Any]:
    """
    Single aggregated Space Lab endpoint returning live Space Weather (with LEO drag
    multiplier), Deep-Space Missions (Voyager 1/2, JWST, New Horizons, Parker, ISS),
    Upcoming Rocket Launches, Space Events, Near-Earth Asteroids, and NASA APOD.
    """
    now = datetime.now(timezone.utc)
    tasks = {
        "weather": lambda: fetch_space_weather(force_refresh=force_refresh),
        "missions": lambda: get_all_missions(use_horizons=False, include_iss=include_iss),
        "events": lambda: fetch_all_space_events(force_refresh=force_refresh, include_apod=True),
    }
    out: Dict[str, Any] = {"generated_at_utc": now.isoformat(), "errors": {}}

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(fn): key for key, fn in tasks.items()}
        for fut, key in futs.items():
            try:
                out[key] = fut.result()
            except Exception as exc:
                out[key] = None
                out["errors"][key] = str(exc)

    return out
