from typing import Any, Dict, List, Optional, Literal
from pathlib import Path
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.config import settings
from src.data.live_catalog import (
    DEFAULT_SCAN_GROUPS,
    FEATURED_TARGETS,
    LIVE_DEBRIS_GROUPS,
    fetch_live_target_tle,
)
from src.physics.cdm import format_ccsds_cdm_kvn
from src.simulation.service import (
    run_avoidance_from_payload,
    run_from_payload,
    run_live_scan,
    run_monte_carlo_from_payload,
    run_trade_space_from_payload,
)

router = APIRouter()
_WORKSPACE_ROOT = Path(settings.BASE_DIR).resolve()


class Vec3(BaseModel):
    x: float
    y: float
    z: float


class TLEObj(BaseModel):
    name: str = "OBJ"
    tle1: str
    tle2: str
    norad_id: Optional[int] = None


class DebrisState(BaseModel):
    name: str = "debris"
    pos: Vec3
    vel: Vec3
    ballistic_coeff: Optional[float] = None
    cov_pos: Optional[List[List[float]]] = None
    cov_vel: Optional[List[List[float]]] = None


class RunRequest(BaseModel):
    mode: Literal["engine1", "engine2", "auto", "pipeline"] = "auto"
    lookahead: float = Field(default=600.0, gt=0, allow_inf_nan=False)
    dt: float = Field(default=1.0, gt=0, allow_inf_nan=False)

    # Manual mode
    sat_pos: Optional[Vec3] = None
    sat_vel: Optional[Vec3] = None
    debris_states: Optional[List[DebrisState]] = None

    # TLE mode
    satellite_tle: Optional[TLEObj] = None
    debris_tles: Optional[List[TLEObj]] = None
    epoch_utc: Optional[str] = None

    max_candidates: int = Field(default=10, ge=1, le=100)


class RealTLERequest(BaseModel):
    mode: Literal["engine1", "engine2", "auto", "pipeline"] = "auto"
    lookahead: float = Field(default=900.0, gt=0, allow_inf_nan=False)
    dt: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    satellite_norad_id: int
    max_candidates: int = Field(default=10, ge=1, le=100)

    # backend file or uploaded text
    debris_source: str = "backend"   # "backend" | "upload"
    debris_file: str = "debris_ids.txt"
    debris_ids_text: Optional[str] = None


class LiveScanRequest(BaseModel):
    target_norad_id: int = Field(default=25544, gt=0)
    groups: Optional[List[str]] = None
    force_refresh: bool = True
    lookahead: float = Field(default=5400.0, gt=0, le=86400.0, allow_inf_nan=False)
    altitude_buffer_km: float = Field(default=150.0, ge=10.0, le=5000.0, allow_inf_nan=False)
    max_debris: int = Field(default=120, ge=1, le=500)
    max_confirmations: int = Field(default=5, ge=0, le=15)
    compute_avoidance: bool = True
    avoidance_delta_v_ms: float = Field(default=0.5, gt=0, le=50.0, allow_inf_nan=False)
    allow_stale_fallback: bool = True


class AvoidanceRequest(BaseModel):
    lookahead: float = Field(default=900.0, gt=0, le=14400.0, allow_inf_nan=False)
    delta_v_ms: float = Field(default=0.5, gt=0, le=50.0, allow_inf_nan=False)
    burn_time_s: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    dt: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    enable_drag: bool = True
    min_perigee_km: float = Field(default=160.0, ge=0.0, le=2000.0)
    debris_id: Optional[str] = None

    # Manual states
    sat_pos: Optional[Vec3] = None
    sat_vel: Optional[Vec3] = None
    debris_states: Optional[List[DebrisState]] = None

    # TLE states
    satellite_tle: Optional[TLEObj] = None
    debris_tles: Optional[List[TLEObj]] = None
    epoch_utc: Optional[str] = None

    # Live NORAD shortcut (automatically fetches fresh TLEs)
    satellite_norad_id: Optional[int] = Field(default=None, gt=0)
    debris_norad_id: Optional[int] = Field(default=None, gt=0)


class TradeSpaceRequest(BaseModel):
    lookahead: float = Field(default=900.0, gt=0, le=14400.0, allow_inf_nan=False)
    delta_v_ms: float = Field(default=0.5, gt=0, le=50.0, allow_inf_nan=False)
    n_points: int = Field(default=6, ge=3, le=10)
    enable_drag: bool = True
    debris_id: Optional[str] = None

    sat_pos: Optional[Vec3] = None
    sat_vel: Optional[Vec3] = None
    debris_states: Optional[List[DebrisState]] = None

    satellite_tle: Optional[TLEObj] = None
    debris_tles: Optional[List[TLEObj]] = None
    epoch_utc: Optional[str] = None

    satellite_norad_id: Optional[int] = Field(default=None, gt=0)
    debris_norad_id: Optional[int] = Field(default=None, gt=0)


class CdmExportRequest(BaseModel):
    object1_name: str = "ISS (ZARYA)"
    object1_norad: Optional[int] = 25544
    object2_name: str = "DEBRIS"
    object2_norad: Optional[int] = None
    tca_utc: str
    miss_distance_m: float
    relative_speed_ms: Optional[float] = None
    miss_rtn_m: Optional[Dict[str, float]] = None
    collision_probability: Optional[float] = None
    avoidance: Optional[Dict[str, Any]] = None


class MonteCarloRequest(BaseModel):
    lookahead: float = Field(default=600.0, gt=0, le=7200.0, allow_inf_nan=False)
    dt: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    num_simulations: int = Field(default=100, ge=5, le=2000)
    seed: Optional[int] = None
    enable_drag: bool = True
    debris_id: Optional[str] = None

    # Manual states
    sat_pos: Optional[Vec3] = None
    sat_vel: Optional[Vec3] = None
    debris_states: Optional[List[DebrisState]] = None

    # TLE states
    satellite_tle: Optional[TLEObj] = None
    debris_tles: Optional[List[TLEObj]] = None
    epoch_utc: Optional[str] = None

    # Live NORAD shortcut
    satellite_norad_id: Optional[int] = Field(default=None, gt=0)
    debris_norad_id: Optional[int] = Field(default=None, gt=0)


def _vec3_to_list(v: Any):
    if v is None:
        return None
    if isinstance(v, dict):
        return [v.get("x"), v.get("y"), v.get("z")]
    if hasattr(v, "x") and hasattr(v, "y") and hasattr(v, "z"):
        return [v.x, v.y, v.z]
    return v


def _prune_none(obj: Any) -> Any:
    """
    Remove None keys recursively.
    Prevents service from switching mode because satellite_tle exists with null.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if v is None:
                continue
            out[k] = _prune_none(v)
        return out
    if isinstance(obj, list):
        return [_prune_none(x) for x in obj if x is not None]
    return obj


def _normalize_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    if payload.get("sat_pos") is not None:
        payload["sat_pos"] = _vec3_to_list(payload["sat_pos"])
    if payload.get("sat_vel") is not None:
        payload["sat_vel"] = _vec3_to_list(payload["sat_vel"])

    if payload.get("debris_states"):
        for d in payload["debris_states"]:
            if d.get("pos") is not None:
                d["pos"] = _vec3_to_list(d["pos"])
            if d.get("vel") is not None:
                d["vel"] = _vec3_to_list(d["vel"])

    return _prune_none(payload)


def _resolve_safe_debris_file(filepath: str) -> Path:
    """
    Prevent path traversal: only allow .txt files located inside the workspace root.
    """
    raw = (filepath or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="debris_file path is empty")

    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = _WORKSPACE_ROOT / candidate
    resolved = candidate.resolve()

    try:
        resolved.relative_to(_WORKSPACE_ROOT)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid debris_file path: access outside workspace is forbidden",
        )

    if resolved.suffix.lower() != ".txt":
        raise HTTPException(status_code=400, detail="debris_file must be a .txt file")

    return resolved


def _load_debris_ids(filepath: str) -> List[int]:
    path = _resolve_safe_debris_file(filepath)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Debris file not found: {filepath}")

    ids: List[int] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            try:
                ids.append(int(s))
            except ValueError:
                continue

    if not ids:
        raise HTTPException(status_code=400, detail=f"No valid NORAD IDs found in {filepath}")

    return ids


def _parse_debris_ids_text(text: str) -> List[int]:
    ids: List[int] = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        try:
            ids.append(int(s))
        except ValueError:
            continue

    if not ids:
        raise HTTPException(
            status_code=400,
            detail="No valid NORAD IDs found in uploaded/pasted text",
        )
    return ids


def _attach_live_norads_if_requested(payload: Dict[str, Any]) -> Dict[str, Any]:
    sat_id = payload.pop("satellite_norad_id", None)
    deb_id = payload.pop("debris_norad_id", None)
    if sat_id is not None and deb_id is not None:
        sat_rec = fetch_live_target_tle(int(sat_id), force_refresh=True)
        deb_rec = fetch_live_target_tle(int(deb_id), force_refresh=True)
        payload["satellite_tle"] = {
            "name": sat_rec["name"],
            "norad_id": sat_rec["norad_id"],
            "tle1": sat_rec["tle1"],
            "tle2": sat_rec["tle2"],
        }
        payload["debris_tles"] = [
            {
                "name": deb_rec["name"],
                "norad_id": deb_rec["norad_id"],
                "tle1": deb_rec["tle1"],
                "tle2": deb_rec["tle2"],
            }
        ]
        payload.setdefault("epoch_utc", datetime.now(timezone.utc).isoformat())
    return payload


@router.get("/presets/manual-leo")
def preset_manual_leo() -> Dict[str, Any]:
    return {
        "mode": "auto",
        "lookahead": 900.0,
        "dt": 2.0,
        "max_candidates": 10,
        "sat_pos": {"x": 6778137.0, "y": 0.0, "z": 0.0},
        "sat_vel": {"x": 0.0, "y": 7660.0, "z": 0.0},
        "debris_states": [
            {
                "name": "DEB-1",
                "pos": {"x": 6778137.0 + 150.0, "y": 800.0, "z": 0.0},
                "vel": {"x": -0.2, "y": 7660.0 - 0.6, "z": 0.0},
            }
        ],
    }


@router.get("/live-catalog/groups")
def live_catalog_groups() -> Dict[str, Any]:
    return {
        "default_groups": list(DEFAULT_SCAN_GROUPS),
        "groups": LIVE_DEBRIS_GROUPS,
        "featured_targets": FEATURED_TARGETS,
    }


@router.post("/live-scan")
def live_scan(req: Optional[LiveScanRequest] = None) -> Dict[str, Any]:
    """
    One-click fully automated Live Space Scan:
    Fetches fresh live orbital TLEs directly from CelesTrak (no static NORAD file),
    runs Hoots orbital-shell filtering + vectorized SGP4 Engine-1 screening +
    Engine-2 RK45 confirmation + physics-verified RTN avoidance optimization.
    """
    cfg = req or LiveScanRequest()
    try:
        return run_live_scan(
            target_norad_id=cfg.target_norad_id,
            groups=cfg.groups,
            force_refresh=cfg.force_refresh,
            lookahead=cfg.lookahead,
            altitude_buffer_km=cfg.altitude_buffer_km,
            max_debris=cfg.max_debris,
            max_confirmations=cfg.max_confirmations,
            compute_avoidance=cfg.compute_avoidance,
            avoidance_delta_v_ms=cfg.avoidance_delta_v_ms,
            allow_stale_fallback=cfg.allow_stale_fallback,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/avoidance")
def avoidance(req: AvoidanceRequest) -> Dict[str, Any]:
    """
    Compute and verify an optimal collision avoidance burn in the satellite's RTN
    orbital frame using full Engine-2 RK45 propagation.
    """
    payload = _normalize_payload(req.model_dump(mode="json"))
    try:
        payload = _attach_live_norads_if_requested(payload)
        return run_avoidance_from_payload(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/trade-space")
def burn_trade_space(req: TradeSpaceRequest) -> Dict[str, Any]:
    """
    Sweep burn lead times prior to TCA using Engine-2 RK45 propagation to compare
    Prograde (+T), Retrograde (-T), Radial (+R), and Normal (+N) effectiveness.
    """
    payload = _normalize_payload(req.model_dump(mode="json"))
    try:
        payload = _attach_live_norads_if_requested(payload)
        return run_trade_space_from_payload(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/cdm")
def export_cdm(req: CdmExportRequest) -> Dict[str, Any]:
    """Generate a CCSDS 508.0-B-1 Conjunction Data Message (KVN text format)."""
    kvn = format_ccsds_cdm_kvn(
        object1_name=req.object1_name,
        object1_norad=req.object1_norad,
        object2_name=req.object2_name,
        object2_norad=req.object2_norad,
        tca_utc=req.tca_utc,
        miss_distance_m=req.miss_distance_m,
        relative_speed_ms=req.relative_speed_ms,
        miss_rtn_m=req.miss_rtn_m,
        collision_probability=req.collision_probability,
        avoidance=req.avoidance,
    )
    return {
        "format": "CCSDS-CDM-1.0-KVN",
        "filename": f"CDM_{req.object1_norad or 'SAT'}_{req.object2_norad or 'DEB'}.txt",
        "kvn": kvn,
    }


@router.post("/monte-carlo")
def monte_carlo(req: MonteCarloRequest) -> Dict[str, Any]:
    """
    Run covariance-aware Monte Carlo conjunction confirmation via Engine-2 RK45.
    """
    payload = _normalize_payload(req.model_dump(mode="json"))
    try:
        payload = _attach_live_norads_if_requested(payload)
        return run_monte_carlo_from_payload(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/")
def run(req: RunRequest) -> Dict[str, Any]:
    payload = _normalize_payload(req.model_dump(mode="json"))

    if "satellite_tle" in payload:
        st = payload["satellite_tle"]
        if not st.get("tle1") or not st.get("tle2"):
            raise HTTPException(status_code=422, detail="satellite_tle.tle1 and satellite_tle.tle2 are required")

    try:
        return run_from_payload(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/real-tle")
def run_real_tle(req: RealTLERequest) -> Dict[str, Any]:
    from src.data.tle_fetcher import fetch_tle

    epoch0 = datetime.now(timezone.utc)

    if req.debris_source == "upload":
        if not req.debris_ids_text or not req.debris_ids_text.strip():
            raise HTTPException(
                status_code=422,
                detail="debris_ids_text is required when debris_source='upload'",
            )
        debris_ids = _parse_debris_ids_text(req.debris_ids_text)
    else:
        debris_ids = _load_debris_ids(req.debris_file)

    sat_name, sat_tle1, sat_tle2 = fetch_tle(req.satellite_norad_id)

    debris_tles = []
    skipped = []

    for did in debris_ids:
        try:
            name_d, tle1_d, tle2_d = fetch_tle(did)
            debris_tles.append(
                {
                    "name": name_d or f"NORAD-{did}",
                    "norad_id": did,
                    "tle1": tle1_d,
                    "tle2": tle2_d,
                }
            )
        except Exception as e:
            skipped.append({"norad_id": did, "error": str(e)})

    payload = {
        "mode": req.mode,
        "lookahead": req.lookahead,
        "dt": req.dt,
        "epoch_utc": epoch0.isoformat(),
        "max_candidates": req.max_candidates,
        "satellite_tle": {
            "name": sat_name or f"NORAD-{req.satellite_norad_id}",
            "norad_id": req.satellite_norad_id,
            "tle1": sat_tle1,
            "tle2": sat_tle2,
        },
        "debris_tles": debris_tles,
    }

    result = run_from_payload(payload)
    result["real_tle_meta"] = {
        "satellite_norad_id": req.satellite_norad_id,
        "debris_source": req.debris_source,
        "debris_file": req.debris_file if req.debris_source == "backend" else None,
        "loaded_debris_count": len(debris_tles),
        "skipped_debris": skipped,
    }
    return result
