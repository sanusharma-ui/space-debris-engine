"""
Live NASA Deep Space Network (DSN) Real-Time Antenna Telemetry.

Fetches and parses the official NASA JPL Eyes live DSN XML stream
(https://eyes.nasa.gov/dsn/data/dsn.xml), reporting which deep-space antennas
at Goldstone (California), Madrid (Spain), and Canberra (Australia) are
actively communicating with spacecraft right now (e.g. Voyager 1/2, JWST,
Mars Reconnaissance Orbiter, Parker Solar Probe, Europa Clipper).
"""
from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

NASA_DSN_XML_URL = "https://eyes.nasa.gov/dsn/data/dsn.xml"
_DSN_CACHE_TTL_S = 30.0
_DSN_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}

_HEADERS = {
    "User-Agent": "SpaceDebrisLab/1.0 (NASA DSN Live Monitor)",
    "Accept": "application/xml, text/xml, */*",
}

_STATION_LOCATIONS: Dict[str, Dict[str, str]] = {
    "gdscc": {"name": "Goldstone", "region": "California, USA", "code": "GDSCC"},
    "mdscc": {"name": "Madrid", "region": "Spain", "code": "MDSCC"},
    "cdscc": {"name": "Canberra", "region": "Australia", "code": "CDSCC"},
}

_SPACECRAFT_NAMES: Dict[str, str] = {
    "VGR1": "Voyager 1",
    "VGR2": "Voyager 2",
    "JWST": "James Webb Space Telescope",
    "MRO": "Mars Reconnaissance Orbiter",
    "M20": "Perseverance Rover (Mars 2020)",
    "MSL": "Curiosity Rover (MSL)",
    "MVN": "MAVEN",
    "ODY": "Mars Odyssey",
    "MEX": "Mars Express",
    "TGO": "ExoMars Trace Gas Orbiter",
    "PSP": "Parker Solar Probe",
    "NHPC": "New Horizons",
    "JNO": "Juno (Jupiter)",
    "EURC": "Europa Clipper",
    "PSY": "Psyche",
    "LUCY": "Lucy",
    "ORX": "OSIRIS-APEX",
    "LRO": "Lunar Reconnaissance Orbiter",
    "KPLO": "Danuri (KPLO)",
    "SOHO": "SOHO Solar Observatory",
    "STA": "STEREO-A",
    "CHDR": "Chandra X-ray Observatory",
    "TESS": "TESS Exoplanet Hunter",
    "ACE": "Advanced Composition Explorer",
    "WIND": "WIND Heliophysics",
    "DSCO": "DSCOVR",
    "BEPI": "BepiColombo",
    "JUICE": "ESA JUICE",
    "HERA": "ESA Hera",
    "MMX": "MMX",
    "CAP": "CAPSTONE",
}


def _safe_float(val: Optional[str]) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if f == f else None
    except Exception:
        return None


def _frequency_band(freq_hz: Optional[float]) -> Optional[str]:
    if freq_hz is None or freq_hz <= 0:
        return None
    ghz = freq_hz / 1e9
    if 1.5 <= ghz < 4.0:
        return "S-Band"
    if 7.0 <= ghz < 12.0:
        return "X-Band"
    if 25.0 <= ghz < 40.0:
        return "Ka-Band"
    return f"{ghz:.2f} GHz"


def _format_data_rate(bps: Optional[float]) -> Optional[str]:
    if bps is None or bps <= 0:
        return None
    if bps >= 1e6:
        return f"{bps / 1e6:.2f} Mbps"
    if bps >= 1e3:
        return f"{bps / 1e3:.2f} kbps"
    return f"{bps:.0f} bps"


def parse_dsn_xml(xml_text: str, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
    """
    Parse NASA JPL Eyes DSN XML into structured station complexes and active
    antenna communication links.
    """
    now = now_utc or datetime.now(timezone.utc)
    root = ET.fromstring(xml_text)

    stations: List[Dict[str, Any]] = []
    active_links: List[Dict[str, Any]] = []

    current_station: Optional[Dict[str, Any]] = None

    for elem in list(root):
        tag = elem.tag.lower()
        if tag == "station":
            st_key = (elem.attrib.get("name") or "").lower()
            meta = _STATION_LOCATIONS.get(
                st_key,
                {
                    "name": elem.attrib.get("friendlyName") or st_key.upper(),
                    "region": "",
                    "code": st_key.upper(),
                },
            )
            current_station = {
                "id": st_key,
                "name": elem.attrib.get("friendlyName") or meta["name"],
                "region": meta["region"],
                "code": meta["code"],
                "dishes": [],
                "active_dish_count": 0,
            }
            stations.append(current_station)

        elif tag == "dish":
            dish_name = elem.attrib.get("name") or "DSS"
            az = _safe_float(elem.attrib.get("azimuthAngle"))
            el = _safe_float(elem.attrib.get("elevationAngle"))
            wind = _safe_float(elem.attrib.get("windSpeed"))
            activity = (elem.attrib.get("activity") or "").strip()

            targets: Dict[str, Dict[str, Any]] = {}
            down_signals: List[Dict[str, Any]] = []
            up_signals: List[Dict[str, Any]] = []

            for child in list(elem):
                ctag = child.tag.lower()
                if ctag == "target":
                    sc_code = (child.attrib.get("name") or "").upper()
                    if sc_code:
                        targets[sc_code] = {
                            "code": sc_code,
                            "name": _SPACECRAFT_NAMES.get(sc_code, sc_code),
                            "upleg_range_km": _safe_float(child.attrib.get("uplegRange")),
                            "downleg_range_km": _safe_float(child.attrib.get("downlegRange")),
                            "rtlt_s": _safe_float(child.attrib.get("rtlt")),
                        }
                elif ctag == "downsignal":
                    active_flag = (child.attrib.get("active") or "").lower() == "true"
                    sig_type = (child.attrib.get("signalType") or "").lower()
                    sc_code = (child.attrib.get("spacecraft") or "").upper()
                    freq_hz = _safe_float(child.attrib.get("frequency"))
                    rate_bps = _safe_float(child.attrib.get("dataRate"))
                    power_dbm = _safe_float(child.attrib.get("power"))
                    if active_flag or (sig_type and sig_type != "none" and sc_code):
                        down_signals.append(
                            {
                                "spacecraft_code": sc_code,
                                "spacecraft_name": _SPACECRAFT_NAMES.get(sc_code, sc_code or "Unknown"),
                                "signal_type": sig_type or "data",
                                "data_rate_bps": rate_bps,
                                "data_rate_str": _format_data_rate(rate_bps),
                                "frequency_hz": freq_hz,
                                "band": _frequency_band(freq_hz),
                                "power_dbm": power_dbm,
                            }
                        )
                elif ctag == "upsignal":
                    active_flag = (child.attrib.get("active") or "").lower() == "true"
                    sig_type = (child.attrib.get("signalType") or "").lower()
                    sc_code = (child.attrib.get("spacecraft") or "").upper()
                    freq_hz = _safe_float(child.attrib.get("frequency"))
                    power_kw = _safe_float(child.attrib.get("power"))
                    if active_flag or (sig_type and sig_type != "none" and sc_code):
                        up_signals.append(
                            {
                                "spacecraft_code": sc_code,
                                "spacecraft_name": _SPACECRAFT_NAMES.get(sc_code, sc_code or "Unknown"),
                                "signal_type": sig_type or "data",
                                "frequency_hz": freq_hz,
                                "band": _frequency_band(freq_hz),
                                "power_kw": power_kw,
                            }
                        )

            is_active = bool(down_signals or up_signals or targets)
            dish_record = {
                "name": dish_name,
                "station": current_station["name"] if current_station else "DSN",
                "station_region": current_station["region"] if current_station else "",
                "azimuth_deg": az,
                "elevation_deg": el,
                "wind_speed_kmh": wind,
                "activity": activity,
                "is_active": is_active,
                "targets": list(targets.values()),
                "down_signals": down_signals,
                "up_signals": up_signals,
            }

            if current_station is not None:
                current_station["dishes"].append(dish_record)
                if is_active:
                    current_station["active_dish_count"] += 1

            if is_active:
                primary_down = down_signals[0] if down_signals else None
                primary_up = up_signals[0] if up_signals else None
                sc_code = (
                    (primary_down or {}).get("spacecraft_code")
                    or (primary_up or {}).get("spacecraft_code")
                    or (next(iter(targets.keys())) if targets else "")
                )
                tgt = targets.get(sc_code, {})
                active_links.append(
                    {
                        "dish": dish_name,
                        "station": dish_record["station"],
                        "station_region": dish_record["station_region"],
                        "spacecraft_code": sc_code,
                        "spacecraft_name": _SPACECRAFT_NAMES.get(sc_code, sc_code or "Deep Space Target"),
                        "direction": (
                            "TX + RX"
                            if (primary_up and primary_down)
                            else "RX (Downlink)"
                            if primary_down
                            else "TX (Uplink)"
                            if primary_up
                            else "Tracking"
                        ),
                        "data_rate_bps": primary_down.get("data_rate_bps") if primary_down else None,
                        "data_rate_str": primary_down.get("data_rate_str") if primary_down else None,
                        "band": (primary_down or primary_up or {}).get("band"),
                        "power_dbm": primary_down.get("power_dbm") if primary_down else None,
                        "tx_power_kw": primary_up.get("power_kw") if primary_up else None,
                        "rtlt_s": tgt.get("rtlt_s"),
                        "range_km": tgt.get("downleg_range_km") or tgt.get("upleg_range_km"),
                        "azimuth_deg": az,
                        "elevation_deg": el,
                    }
                )

    # Sort active links so Voyager / JWST / iconic deep-space links surface first
    priority = {"VGR1": 0, "VGR2": 1, "JWST": 2, "NHPC": 3, "PSP": 4, "EURC": 5, "M20": 6, "MRO": 7}
    active_links.sort(key=lambda x: (priority.get(x["spacecraft_code"], 50), x["dish"]))

    return {
        "fetched_at_utc": now.isoformat(),
        "source": "NASA JPL Deep Space Network Now",
        "freshness": "live_network",
        "total_stations": len(stations),
        "active_link_count": len(active_links),
        "stations": stations,
        "active_links": active_links,
    }


def fetch_dsn_live(force_refresh: bool = False, timeout: float = 8.0) -> Dict[str, Any]:
    """
    Fetch live NASA Deep Space Network antenna telemetry with 30-second cache
    and graceful offline error reporting.
    """
    now_mono = time.monotonic()
    if (
        not force_refresh
        and _DSN_CACHE["data"] is not None
        and (now_mono - _DSN_CACHE["ts"]) < _DSN_CACHE_TTL_S
    ):
        return {**_DSN_CACHE["data"], "freshness": "live_cache"}

    try:
        resp = requests.get(NASA_DSN_XML_URL, headers=_HEADERS, timeout=timeout)
        resp.raise_for_status()
        parsed = parse_dsn_xml(resp.text)
        _DSN_CACHE["ts"] = now_mono
        _DSN_CACHE["data"] = parsed
        return parsed
    except Exception as exc:
        return {
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "NASA JPL Deep Space Network Now",
            "freshness": "unavailable_offline",
            "total_stations": 3,
            "active_link_count": 0,
            "stations": [
                {"id": k, "name": v["name"], "region": v["region"], "code": v["code"], "dishes": [], "active_dish_count": 0}
                for k, v in _STATION_LOCATIONS.items()
            ],
            "active_links": [],
            "warning": f"Live NASA DSN XML unreachable: {exc}",
        }


def clear_dsn_cache() -> None:
    _DSN_CACHE["ts"] = 0.0
    _DSN_CACHE["data"] = None
