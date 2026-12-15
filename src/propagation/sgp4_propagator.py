from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Dict, Tuple

import numpy as np
from sgp4.api import Satrec, jday

from src.config.settings import GM, RE

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


@dataclass(frozen=True)
class Sgp4State:
    r_m: np.ndarray   # position in meters (TEME)
    v_ms: np.ndarray  # velocity in m/s (TEME)


def _as_utc(t_utc: datetime) -> datetime:
    if t_utc.tzinfo is None:
        return t_utc.replace(tzinfo=timezone.utc)
    return t_utc.astimezone(timezone.utc)


def satrec_from_tle(tle1: str, tle2: str) -> Satrec:
    return Satrec.twoline2rv(tle1, tle2)


def tle_epoch_utc(sat: Satrec) -> datetime:
    """Return the TLE epoch as a timezone-aware UTC datetime."""
    jd_total = float(sat.jdsatepoch) + float(sat.jdsatepochF)
    # Unix epoch 1970-01-01T00:00:00Z is JD 2440587.5
    unix_s = (jd_total - 2440587.5) * 86400.0
    return datetime.fromtimestamp(unix_s, tz=timezone.utc)


def orbital_shell_from_satrec(sat: Satrec) -> Dict[str, float]:
    """
    Fast extraction of orbital shell bounds (perigee/apogee altitude in km,
    inclination in deg, orbital period in minutes) directly from SGP4 mean elements.
    Used for Hoots perigee/apogee altitude pre-filtering.
    """
    # sgp4 Satrec stores semi-major axis `sat.a` in Earth radii (WGS72: radiusearthkm)
    re_km = float(getattr(sat, "radiusearthkm", 6378.135))
    a_km = float(getattr(sat, "a", 0.0)) * re_km
    ecc = float(getattr(sat, "ecco", 0.0))
    incl_deg = float(np.degrees(getattr(sat, "inclo", 0.0)))
    no_kozai = float(getattr(sat, "no_kozai", 0.0))  # rad/min

    if a_km <= 0.0 and no_kozai > 0.0:
        n_rad_s = no_kozai / 60.0
        a_km = ((GM / (n_rad_s ** 2)) ** (1.0 / 3.0)) / 1000.0

    perigee_km = a_km * (1.0 - ecc) - re_km
    apogee_km = a_km * (1.0 + ecc) - re_km
    period_min = (2.0 * np.pi / no_kozai) if no_kozai > 0.0 else 0.0

    return {
        "semi_major_axis_km": float(a_km),
        "eccentricity": float(ecc),
        "inclination_deg": float(incl_deg),
        "perigee_alt_km": float(perigee_km),
        "apogee_alt_km": float(apogee_km),
        "period_min": float(period_min),
    }


def propagate_teme_m(sat: Satrec, t_utc: datetime) -> Sgp4State:
    """
    Propagate using SGP4 to time t_utc (timezone-aware UTC).
    Returns TEME state in meters and m/s (sgp4 returns km and km/s).
    """
    t_utc = _as_utc(t_utc)

    jd, fr = jday(
        t_utc.year, t_utc.month, t_utc.day,
        t_utc.hour, t_utc.minute,
        t_utc.second + t_utc.microsecond * 1e-6,
    )

    e, r_km, v_kms = sat.sgp4(jd, fr)
    if e != 0:
        raise RuntimeError(f"SGP4 error code={e}")

    r_m = np.array(r_km, dtype=float) * 1000.0
    v_ms = np.array(v_kms, dtype=float) * 1000.0
    return Sgp4State(r_m=r_m, v_ms=v_ms)


def propagate_teme_array_m(
    sat: Satrec,
    t0_utc: datetime,
    offsets_s: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized C++-accelerated SGP4 propagation over an array of time offsets (seconds)
    from t0_utc. Returns (r_m [N,3], v_ms [N,3], errors [N]).
    """
    t0_utc = _as_utc(t0_utc)
    offsets = np.asarray(offsets_s, dtype=float)

    jd0, fr0 = jday(
        t0_utc.year, t0_utc.month, t0_utc.day,
        t0_utc.hour, t0_utc.minute,
        t0_utc.second + t0_utc.microsecond * 1e-6,
    )

    day_offsets = offsets / 86400.0
    total_fr = fr0 + day_offsets
    day_carry = np.floor(total_fr)
    jd_arr = np.full_like(offsets, jd0, dtype=float) + day_carry
    fr_arr = total_fr - day_carry

    errs, r_km, v_kms = sat.sgp4_array(jd_arr, fr_arr)
    return (
        np.asarray(r_km, dtype=float) * 1000.0,
        np.asarray(v_kms, dtype=float) * 1000.0,
        np.asarray(errs, dtype=int),
    )


def gmst_radians(t_utc: datetime) -> float:
    """
    Greenwich Mean Sidereal Time (IAU-82 / Vallado) in radians [0, 2*pi).
    """
    t_utc = _as_utc(t_utc)
    jd, fr = jday(
        t_utc.year, t_utc.month, t_utc.day,
        t_utc.hour, t_utc.minute,
        t_utc.second + t_utc.microsecond * 1e-6,
    )
    jd_ut1 = jd + fr
    T = (jd_ut1 - 2451545.0) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * T
        + 0.093104 * (T ** 2)
        - 6.2e-6 * (T ** 3)
    )
    gmst_rad = ((gmst_sec % 86400.0) / 240.0) * (np.pi / 180.0)
    return float(gmst_rad % (2.0 * np.pi))


def teme_to_geodetic(r_teme_m: np.ndarray, t_utc: datetime) -> Dict[str, float]:
    """
    Convert a TEME position vector (meters) at UTC epoch to approximate WGS-84
    sub-satellite geodetic coordinates (latitude_deg, longitude_deg, altitude_km).
    """
    r = np.asarray(r_teme_m, dtype=float)
    theta = gmst_radians(t_utc)
    c, s = np.cos(theta), np.sin(theta)

    # Rotate TEME -> PEF/ECEF around Z by GMST
    x = c * r[0] + s * r[1]
    y = -s * r[0] + c * r[1]
    z = r[2]

    lon = np.degrees(np.arctan2(y, x))
    p = np.hypot(x, y)

    # Iterative Bowring / Heiskanen-Moritz geodetic latitude
    lat = np.arctan2(z, p * (1.0 - _WGS84_E2))
    for _ in range(5):
        sin_lat = np.sin(lat)
        N = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
        lat = np.arctan2(z + _WGS84_E2 * N * sin_lat, p)

    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    N = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    if abs(cos_lat) > 1e-6:
        alt_m = p / cos_lat - N
    else:
        alt_m = abs(z) / max(abs(sin_lat), 1e-9) - N * (1.0 - _WGS84_E2)

    return {
        "latitude_deg": float(np.degrees(lat)),
        "longitude_deg": float(lon),
        "altitude_km": float(alt_m / 1000.0),
    }


def orbital_elements_from_state(r_m: np.ndarray, v_ms: np.ndarray) -> Dict[str, float]:
    """
    Compute osculating Keplerian orbital elements & physical metrics from an inertial
    position (m) and velocity (m/s) state vector.
    """
    r = np.asarray(r_m, dtype=float)
    v = np.asarray(v_ms, dtype=float)
    r_norm = float(np.linalg.norm(r))
    v_norm = float(np.linalg.norm(v))
    if r_norm <= 0.0:
        return {}

    h = np.cross(r, v)
    h_norm = float(np.linalg.norm(h))
    e_vec = (np.cross(v, h) / GM) - (r / r_norm)
    ecc = float(np.linalg.norm(e_vec))

    energy = 0.5 * v_norm * v_norm - GM / r_norm
    if abs(energy) > 1e-12:
        a_m = -GM / (2.0 * energy)
    else:
        a_m = float("inf")

    incl_deg = float(np.degrees(np.arccos(np.clip(h[2] / h_norm, -1.0, 1.0)))) if h_norm > 0 else 0.0
    perigee_km = (a_m * (1.0 - ecc) - RE) / 1000.0 if np.isfinite(a_m) and a_m > 0 else (r_norm - RE) / 1000.0
    apogee_km = (a_m * (1.0 + ecc) - RE) / 1000.0 if np.isfinite(a_m) and a_m > 0 and ecc < 1.0 else float("inf")
    period_min = (2.0 * np.pi * np.sqrt((a_m ** 3) / GM) / 60.0) if (np.isfinite(a_m) and a_m > 0) else 0.0

    # Right Ascension of Ascending Node (RAAN)
    n_vec = np.cross(np.array([0.0, 0.0, 1.0]), h)
    n_norm = float(np.linalg.norm(n_vec))
    if n_norm > 1e-9:
        raan = float(np.degrees(np.arccos(np.clip(n_vec[0] / n_norm, -1.0, 1.0))))
        if n_vec[1] < 0.0:
            raan = 360.0 - raan
    else:
        raan = 0.0

    return {
        "altitude_km": float((r_norm - RE) / 1000.0),
        "speed_kms": float(v_norm / 1000.0),
        "semi_major_axis_km": float(a_m / 1000.0) if np.isfinite(a_m) else None,
        "eccentricity": float(ecc),
        "inclination_deg": float(incl_deg),
        "raan_deg": float(raan),
        "perigee_alt_km": float(perigee_km),
        "apogee_alt_km": float(apogee_km) if np.isfinite(apogee_km) else None,
        "period_min": float(period_min),
    }


def propagate_entity_teme(entity, t_offset_s: float) -> Sgp4State:
    """
    Convenience wrapper: propagate an Entity-like object that has .tle1/.tle2 and optional .epoch_utc.
    If .satrec is already attached, uses it; else builds satrec from tle.
    """
    tle1 = getattr(entity, "tle1", None)
    tle2 = getattr(entity, "tle2", None)
    if not tle1 or not tle2:
        raise RuntimeError("Entity missing tle1/tle2 for SGP4 propagation")

    sat = getattr(entity, "satrec", None)
    if sat is None:
        sat = satrec_from_tle(tle1, tle2)

    epoch = getattr(entity, "epoch_utc", None)
    if epoch is None:
        epoch = datetime.now(timezone.utc)
    else:
        epoch = _as_utc(epoch)

    return propagate_teme_m(sat, epoch + timedelta(seconds=float(t_offset_s)))
