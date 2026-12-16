"""
Live Solar System Orrery Ephemeris (JPL Standish J2000 Mean Elements).

Computes real-time heliocentric ecliptic coordinates (AU) for all 8 planets plus
iconic deep-space missions (Voyager 1, Voyager 2, New Horizons, JWST, Parker
Solar Probe) and the live Earth Sub-Solar Point for day/night terminator rendering.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from src.physics.ephemeris import AU, seconds_since_j2000, sun_position
from src.propagation.sgp4_propagator import gmst_radians

AU_KM = AU / 1000.0
OBLIQUITY_J2000_RAD = math.radians(23.439291)

# JPL Standish J2000.0 Keplerian elements & rates per Julian century (1800-2050)
# a (AU), e, I (deg), L (deg), varpi (deg), Omega (deg) + century rates
_PLANET_ELEMENTS: List[Dict[str, Any]] = [
    {
        "id": "mercury",
        "name": "Mercury",
        "color": "#a1a1aa",
        "radius_px": 3.0,
        "period_days": 87.97,
        "fact": "Smallest planet; races around the Sun at ~47 km/s every 88 Earth days.",
        "a0": 0.38709927, "ad": 0.00000037,
        "e0": 0.20563593, "ed": 0.00001906,
        "I0": 7.00497902, "Id": -0.00594749,
        "L0": 252.25032350, "Ld": 149472.67411175,
        "w0": 77.45779628, "wd": 0.16047689,
        "O0": 48.33076593, "Od": -0.12534081,
    },
    {
        "id": "venus",
        "name": "Venus",
        "color": "#eab308",
        "radius_px": 4.2,
        "period_days": 224.70,
        "fact": "Brightest planet in Earth's sky with a runaway greenhouse atmosphere (~465 °C).",
        "a0": 0.72333566, "ad": 0.00000390,
        "e0": 0.00677672, "ed": -0.00004107,
        "I0": 3.39467605, "Id": -0.00078890,
        "L0": 181.97909950, "Ld": 58517.81538729,
        "w0": 131.60246718, "wd": 0.00268329,
        "O0": 76.67984255, "Od": -0.27769418,
    },
    {
        "id": "earth",
        "name": "Earth",
        "color": "#38bdf8",
        "radius_px": 4.6,
        "period_days": 365.256,
        "fact": "Our home base — orbits at 1.00 AU (~150 million km) at 29.8 km/s.",
        "a0": 1.00000261, "ad": 0.00000562,
        "e0": 0.01671123, "ed": -0.00004392,
        "I0": -0.00001531, "Id": -0.01294668,
        "L0": 100.46457166, "Ld": 35999.37244981,
        "w0": 102.93768193, "wd": 0.32327364,
        "O0": 0.0, "Od": 0.0,
    },
    {
        "id": "mars",
        "name": "Mars",
        "color": "#f97316",
        "radius_px": 3.6,
        "period_days": 686.98,
        "fact": "Home to NASA's Perseverance & Curiosity rovers and multiple active orbiters.",
        "a0": 1.52371034, "ad": 0.00001847,
        "e0": 0.09339410, "ed": 0.00007882,
        "I0": 1.84969142, "Id": -0.00813131,
        "L0": -4.55343205, "Ld": 19140.30268499,
        "w0": -23.94362959, "wd": 0.44441088,
        "O0": 49.55953891, "Od": -0.29257343,
    },
    {
        "id": "jupiter",
        "name": "Jupiter",
        "color": "#fbbf24",
        "radius_px": 6.8,
        "period_days": 4332.59,
        "fact": "Largest planet — its gravity assisted both Voyagers and currently hosts Juno.",
        "a0": 5.20288700, "ad": -0.00011607,
        "e0": 0.04838624, "ed": -0.00013253,
        "I0": 1.30439695, "Id": -0.00183714,
        "L0": 34.39644051, "Ld": 3034.74612775,
        "w0": 14.72847983, "wd": 0.21252668,
        "O0": 100.47390909, "Od": 0.20469106,
    },
    {
        "id": "saturn",
        "name": "Saturn",
        "color": "#fde68a",
        "radius_px": 5.8,
        "period_days": 10759.22,
        "fact": "Ringed gas giant visited by Voyager 1 (1980), Voyager 2 (1981), and Cassini.",
        "a0": 9.53667594, "ad": -0.00125060,
        "e0": 0.05386179, "ed": -0.00050991,
        "I0": 2.48599187, "Id": 0.00193609,
        "L0": 49.95424423, "Ld": 1222.49362201,
        "w0": 92.59887831, "wd": -0.41897216,
        "O0": 113.66242448, "Od": -0.28867794,
    },
    {
        "id": "uranus",
        "name": "Uranus",
        "color": "#67e8f9",
        "radius_px": 4.8,
        "period_days": 30688.5,
        "fact": "Ice giant tilted 98° on its side; only spacecraft ever to visit was Voyager 2 (1986).",
        "a0": 19.18916464, "ad": -0.00196176,
        "e0": 0.04725744, "ed": -0.00004397,
        "I0": 0.77263783, "Id": -0.00242939,
        "L0": 313.23810451, "Ld": 428.48202785,
        "w0": 170.95427630, "wd": 0.40805281,
        "O0": 74.01692503, "Od": 0.04240589,
    },
    {
        "id": "neptune",
        "name": "Neptune",
        "color": "#60a5fa",
        "radius_px": 4.8,
        "period_days": 60182.0,
        "fact": "Farthest major planet at ~30 AU; Voyager 2 flew past Triton and Neptune in 1989.",
        "a0": 30.06992276, "ad": 0.00026291,
        "e0": 0.00859048, "ed": 0.00005105,
        "I0": 1.77004347, "Id": 0.00035372,
        "L0": -55.12002969, "Ld": 218.45945325,
        "w0": 44.96476227, "wd": -0.32241464,
        "O0": 131.78422574, "Od": -0.00508664,
    },
]


def _solve_kepler(M_rad: float, e: float) -> float:
    E = M_rad
    for _ in range(10):
        dE = (E - e * math.sin(E) - M_rad) / (1.0 - e * math.cos(E))
        E -= dE
        if abs(dE) < 1e-11:
            break
    return E


def _planet_heliocentric_ecliptic(elem: Dict[str, Any], T_centuries: float) -> Dict[str, Any]:
    a = elem["a0"] + elem["ad"] * T_centuries
    e = elem["e0"] + elem["ed"] * T_centuries
    I = math.radians(elem["I0"] + elem["Id"] * T_centuries)
    L = elem["L0"] + elem["Ld"] * T_centuries
    w_bar = elem["w0"] + elem["wd"] * T_centuries
    O = math.radians(elem["O0"] + elem["Od"] * T_centuries)

    omega = math.radians(w_bar - (elem["O0"] + elem["Od"] * T_centuries))
    M_deg = (L - w_bar) % 360.0
    if M_deg > 180.0:
        M_deg -= 360.0
    M = math.radians(M_deg)
    E = _solve_kepler(M, e)

    x_orb = a * (math.cos(E) - e)
    y_orb = a * math.sqrt(max(0.0, 1.0 - e * e)) * math.sin(E)

    cO, sO = math.cos(O), math.sin(O)
    cw, sw = math.cos(omega), math.sin(omega)
    cI, sI = math.cos(I), math.sin(I)

    x_ecl = (cw * cO - sw * sO * cI) * x_orb + (-sw * cO - cw * sO * cI) * y_orb
    y_ecl = (cw * sO + sw * cO * cI) * x_orb + (-sw * sO + cw * cO * cI) * y_orb
    z_ecl = (sw * sI) * x_orb + (cw * sI) * y_orb

    r_au = math.sqrt(x_ecl * x_ecl + y_ecl * y_ecl + z_ecl * z_ecl)
    lon_deg = (math.degrees(math.atan2(y_ecl, x_ecl)) + 360.0) % 360.0
    # Vis-viva orbital speed around Sun (km/s)
    gm_sun = 1.3271244e20
    speed_kms = math.sqrt(max(0.0, gm_sun * (2.0 / (r_au * AU) - 1.0 / (a * AU)))) / 1000.0

    return {
        "id": elem["id"],
        "name": elem["name"],
        "type": "planet",
        "color": elem["color"],
        "radius_px": elem["radius_px"],
        "x_au": round(x_ecl, 5),
        "y_au": round(y_ecl, 5),
        "z_au": round(z_ecl, 5),
        "semi_major_axis_au": round(a, 4),
        "eccentricity": round(e, 5),
        "sun_distance_au": round(r_au, 4),
        "ecliptic_lon_deg": round(lon_deg, 2),
        "orbital_speed_kms": round(speed_kms, 2),
        "period_days": elem["period_days"],
        "fact": elem["fact"],
    }


def _equatorial_to_ecliptic_unit(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    x_eq = math.cos(dec) * math.cos(ra)
    y_eq = math.cos(dec) * math.sin(ra)
    z_eq = math.sin(dec)
    c_eps = math.cos(OBLIQUITY_J2000_RAD)
    s_eps = math.sin(OBLIQUITY_J2000_RAD)
    return np.array(
        [
            x_eq,
            y_eq * c_eps + z_eq * s_eps,
            -y_eq * s_eps + z_eq * c_eps,
        ],
        dtype=float,
    )


def sub_solar_point(now_utc: Optional[datetime] = None) -> Dict[str, float]:
    """
    Compute the live geographic Sub-Solar Point (latitude_deg, longitude_deg)
    where the Sun is directly overhead on Earth, used to render the exact
    real-time Day/Night Solar Terminator curve.
    """
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)

    t_j2000 = seconds_since_j2000(now)
    r_sun = sun_position(t_j2000)
    r_norm = float(np.linalg.norm(r_sun))
    if r_norm <= 0:
        return {"latitude_deg": 0.0, "longitude_deg": 0.0}

    # Right Ascension & Declination of the Sun in ECI
    dec_rad = math.asin(max(-1.0, min(1.0, float(r_sun[2]) / r_norm)))
    ra_rad = math.atan2(float(r_sun[1]), float(r_sun[0]))
    gmst = gmst_radians(now)

    # Sub-solar longitude = (RA - GMST) wrapped to [-180, +180]
    lon_deg = (math.degrees(ra_rad - gmst) + 540.0) % 360.0 - 180.0
    lat_deg = math.degrees(dec_rad)
    return {
        "latitude_deg": round(lat_deg, 3),
        "longitude_deg": round(lon_deg, 3),
    }


def compute_solar_system_orrery(now_utc: Optional[datetime] = None) -> Dict[str, Any]:
    """
    Compute live heliocentric ecliptic positions for all 8 planets + iconic
    spacecraft (Voyager 1, Voyager 2, New Horizons, JWST, Parker Solar Probe).
    """
    from src.space.missions import _DEEP_SPACE_PROBES, compute_deep_space_telemetry

    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)

    t_j2000 = seconds_since_j2000(now)
    T_centuries = t_j2000 / (36525.0 * 86400.0)

    planets = [_planet_heliocentric_ecliptic(el, T_centuries) for el in _PLANET_ELEMENTS]
    earth = next(p for p in planets if p["id"] == "earth")
    earth_vec = np.array([earth["x_au"], earth["y_au"], earth["z_au"]], dtype=float)

    for p in planets:
        p_vec = np.array([p["x_au"], p["y_au"], p["z_au"]], dtype=float)
        p["earth_distance_au"] = round(float(np.linalg.norm(p_vec - earth_vec)), 4)

    spacecraft: List[Dict[str, Any]] = []

    # 1. Voyager 1, Voyager 2, New Horizons in real ecliptic heliocentric coordinates
    probe_colors = {
        "voyager-1": "#38bdf8",
        "voyager-2": "#818cf8",
        "new-horizons": "#34d399",
    }
    for pid in ("voyager-1", "voyager-2", "new-horizons"):
        meta = _DEEP_SPACE_PROBES[pid]
        tel = compute_deep_space_telemetry(pid, now_utc=now, use_horizons=False)["telemetry"]
        r_au = float(tel["sun_distance_au"])
        u_ecl = _equatorial_to_ecliptic_unit(meta["ra_deg"], meta["dec_deg"])
        pos = r_au * u_ecl
        lon_deg = (math.degrees(math.atan2(pos[1], pos[0])) + 360.0) % 360.0
        spacecraft.append(
            {
                "id": pid,
                "name": meta["name"],
                "type": "spacecraft",
                "color": probe_colors[pid],
                "x_au": round(float(pos[0]), 4),
                "y_au": round(float(pos[1]), 4),
                "z_au": round(float(pos[2]), 4),
                "sun_distance_au": round(r_au, 4),
                "earth_distance_au": round(float(tel["earth_distance_au"]), 4),
                "ecliptic_lon_deg": round(lon_deg, 2),
                "orbital_speed_kms": tel["heliocentric_speed_kms"],
                "one_way_light_time_str": tel["one_way_light_time_str"],
                "fact": meta["highlights"][0],
            }
        )

    # 2. James Webb Space Telescope at Sun-Earth L2 (~1.010 AU anti-sunward from Earth)
    earth_r = float(np.linalg.norm(earth_vec))
    jwst_vec = earth_vec * ((earth_r + 0.0101) / max(earth_r, 1e-6))
    spacecraft.append(
        {
            "id": "jwst",
            "name": "James Webb (JWST)",
            "type": "spacecraft",
            "color": "#f59e0b",
            "x_au": round(float(jwst_vec[0]), 5),
            "y_au": round(float(jwst_vec[1]), 5),
            "z_au": round(float(jwst_vec[2]), 5),
            "sun_distance_au": round(float(np.linalg.norm(jwst_vec)), 4),
            "earth_distance_au": 0.0101,
            "ecliptic_lon_deg": earth["ecliptic_lon_deg"],
            "orbital_speed_kms": earth["orbital_speed_kms"],
            "one_way_light_time_str": "5.0s",
            "fact": "Orbits 1.5 million km behind Earth at the Sun-Earth L2 gravity balance point.",
        }
    )

    # 3. Parker Solar Probe (88-day eccentric inner heliosphere orbit)
    period_days = 88.0
    a_psp = 0.388
    e_psp = 0.881
    peri_ref = datetime(2024, 12, 24, 11, 53, 0, tzinfo=timezone.utc)
    dt_days = (now - peri_ref).total_seconds() / 86400.0
    M_psp = 2.0 * math.pi * ((dt_days % period_days) / period_days)
    E_psp = _solve_kepler(M_psp, e_psp)
    x_p = a_psp * (math.cos(E_psp) - e_psp)
    y_p = a_psp * math.sqrt(1.0 - e_psp * e_psp) * math.sin(E_psp)
    # Orient perihelion nicely in ecliptic (~30 deg)
    rot = math.radians(30.0)
    xp_ecl = x_p * math.cos(rot) - y_p * math.sin(rot)
    yp_ecl = x_p * math.sin(rot) + y_p * math.cos(rot)
    r_psp = math.hypot(xp_ecl, yp_ecl)
    gm_sun = 1.3271244e20
    v_psp = math.sqrt(max(0.0, gm_sun * (2.0 / (r_psp * AU) - 1.0 / (a_psp * AU)))) / 1000.0

    spacecraft.append(
        {
            "id": "parker-solar-probe",
            "name": "Parker Solar Probe",
            "type": "spacecraft",
            "color": "#f43f5e",
            "x_au": round(xp_ecl, 5),
            "y_au": round(yp_ecl, 5),
            "z_au": 0.0,
            "semi_major_axis_au": a_psp,
            "eccentricity": e_psp,
            "perihelion_angle_deg": 30.0,
            "sun_distance_au": round(r_psp, 4),
            "earth_distance_au": round(float(np.linalg.norm(np.array([xp_ecl, yp_ecl, 0.0]) - earth_vec)), 4),
            "ecliptic_lon_deg": round((math.degrees(math.atan2(yp_ecl, xp_ecl)) + 360.0) % 360.0, 2),
            "orbital_speed_kms": round(v_psp, 2),
            "fact": "Fastest human-made object (~192 km/s at perihelion), diving directly through the Sun's corona.",
        }
    )

    return {
        "epoch_utc": now.isoformat(),
        "sub_solar_earth": sub_solar_point(now),
        "planets": planets,
        "spacecraft": spacecraft,
        "landmarks": [
            {"name": "Kuiper Belt", "inner_au": 30.0, "outer_au": 50.0},
            {"name": "Heliopause", "radius_au": 120.0},
            {"name": "1 Light-Day", "radius_au": 173.14},
        ],
    }
