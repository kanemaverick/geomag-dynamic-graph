"""Pre-registered configuration for the 2022 SOPHIE–WDC geomagnetic substorm network study.

All station selections, time spans, event filtering rules, control matching rules,
and statistical estimands are fixed a priori before inspecting geomagnetic time series.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

# Defaults relative to the working directory
DEFAULT_WORK_ROOT = Path(".")
DEFAULT_SOPHIE_PATH = DEFAULT_WORK_ROOT / "raw_sophie" / "SOPHIEdataset.csv"

# SOPHIE catalog provenance (Forsyth et al., 2015; EPT80, SuperMAG SML-derived)
SOPHIE_URL = "https://ndownloader.figshare.com/files/45803754"
SOPHIE_DOI = "https://doi.org/10.5522/04/25671921.v1"
SOPHIE_EXPECTED_MD5 = "82f9fcf273a8d0300492ee3ee7dee848"

# WDC Edinburgh API endpoints
WDC_API_BASE = "https://wdcapi.bgs.ac.uk"
WDC_GUIDE_URL = "https://wdc.bgs.ac.uk/how-to-guide"
WDC_OPENAPI_URL = f"{WDC_API_BASE}/openapi.json"

# Study calendar year (pre-registered full year 2022; equinoctial subset = Mar & Sep)
STUDY_YEAR = 2022
STUDY_MONTHS = list(range(1, 13))
EQUINOX_MONTHS = [3, 9]

# Pre-registered 24-station Northern Hemisphere roster (all verified 12/12 months in WDC 2022)
# Includes all 10 available prompt-mentioned stations (BRW, CMO, YKC, FCC, SIT, LER, NUR, UPS, ESK, OTT).
# Prompt-mentioned stations unavailable in WDC 2022 minute catalog (0 months): ABK, TRO, SOD, NAQ, BLC;
# covered regionally by KIR, LYC, BJN, HRN, GDH, LRV, RES, THL.
STATION_CODES: List[str] = [
    # High-latitude polar / auroral (12 stations)
    "THL", "RES", "HRN", "GDH", "BJN", "BRW",
    "YKC", "FCC", "KIR", "CMO", "LRV", "LYC",
    # Sub-auroral (8 stations)
    "SIT", "LER", "NUR", "UPS", "OTT", "SHU", "ESK", "NVS",
    # Lower-mid-latitude (4 stations)
    "BOU", "NGK", "CLF", "MMB",
]

PROMPT_CANDIDATE_STATIONS: List[str] = [
    "ABK", "TRO", "SOD", "LER", "NUR", "UPS", "SIT",
    "BRW", "CMO", "YKC", "FCC", "NAQ", "BLC", "OTT", "ESK",
]

# IGRF-13 (2020.0) centered geomagnetic dipole Gauss coefficients (nT)
IGRF13_G10 = -29404.8
IGRF13_G11 = -1450.9
IGRF13_H11 = 4652.5

# Event filtering & control matching parameters
ISOLATION_HOURS = 3.0            # Minimum separation from prior Phase==2 expansion (hours)
CONTROL_QUIET_HALF_WINDOW = 90   # +/- 90 min around control UTC must have no Phase==2 onset
CONTROL_MIN_SEPARATION = 180     # Minimum separation between distinct matched controls (min)
LAG_MIN = -60
LAG_MAX = 60
WINDOW_LEN = 30                  # Causal trailing window length in minutes: [t-29, t]
MIN_VALID_MINUTES = 25           # Minimum finite minutes per station & common minutes per pair
MIN_VALID_STATIONS = 10          # Minimum active stations per time step
MIN_VALID_PAIRS = 45             # C(10, 2) = 45 minimum valid pairs

# Primary and sensitivity correlation thresholds
PRIMARY_THRESHOLD = 0.7
SENSITIVITY_THRESHOLDS = [0.5, 0.6, 0.7, 0.8]

# Evaluation windows (inclusive lag bounds in minutes relative to onset UTC)
BASELINE_WINDOW = (-55, -35)
PRE_WINDOW = (-15, -5)
POST_WINDOW = (5, 15)
LATE_POST_WINDOW = (20, 35)      # Supplementary late-post window (causal 30-min dH spans [-9,+35], H spans [-10,+35])
STRICT_POST_WINDOW = (31, 45)    # Supplementary 100% strictly post-onset window (dH spans [+2,+45], H spans [+1,+45])

# Cluster bootstrap settings
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261223
MAX_DOWNLOAD_WORKERS = 3         # Strict concurrency cap <= 3


def compute_igrf13_dipole_coords(geog_lat_deg: float, geog_lon_deg: float) -> Tuple[float, float]:
    """Compute centered-dipole geomagnetic (mlat, mlon) in degrees using IGRF-13 (2020) g10, g11, h11."""
    b0 = math.sqrt(IGRF13_G10**2 + IGRF13_G11**2 + IGRF13_H11**2)
    # Geomagnetic North Pole colatitude & east longitude
    pole_colat = math.acos(-IGRF13_G10 / b0)
    pole_lat = math.pi / 2.0 - pole_colat
    pole_lon = math.atan2(-IGRF13_H11, -IGRF13_G11)

    lat = math.radians(geog_lat_deg)
    lon = math.radians(geog_lon_deg)
    sin_mlat = (
        math.sin(lat) * math.sin(pole_lat)
        + math.cos(lat) * math.cos(pole_lat) * math.cos(lon - pole_lon)
    )
    sin_mlat = max(-1.0, min(1.0, sin_mlat))
    mlat = math.degrees(math.asin(sin_mlat))

    # Centered dipole longitude (0 deg meridian passes through geographic south pole from dipole north pole)
    y = math.cos(lat) * math.sin(lon - pole_lon)
    x = (
        math.cos(lat) * math.cos(lon - pole_lon) * math.sin(pole_lat)
        - math.sin(lat) * math.cos(pole_lat)
    )
    mlon = math.degrees(math.atan2(y, x))
    return mlat, mlon


def classify_dipole_band(dipole_mlat: float) -> str:
    """Classify station into pre-registered geomagnetic dipole latitude bands."""
    if dipole_mlat >= 60.0:
        return "High-lat (>=60N)"
    if dipole_mlat >= 50.0:
        return "Sub-auroral (50-60N)"
    return "Mid-lat (<50N)"
