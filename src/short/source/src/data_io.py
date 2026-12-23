"""Read-only parser for Deep Blue Data (DOI 10.7302/keks-rg16) SuperMAG & OMNI 1-min files.

Supports reading either directly from main.zip or from an extracted directory
containing event_01 .. event_37. Never executes any scripts inside the archive.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import zipfile
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

MISSING_SENTINEL = 999999.0
EXPECTED_MAIN_ZIP_SHA256 = (
    "65fc95aa01d666a5de29459c2112d1d1f2c0d81a1f19d6cdaecd32981a7ac364"
)
ARCHIVE_PREFIX = "main/all_events/data"


@dataclass
class RawEventData:
    """Strictly aligned UTC common-minute arrays for one event."""

    event_id: int
    event_name: str
    split: str  # 'train' (2011-2013), 'val' (2014), 'test' (2015-2017)
    year: int
    timestamps: List[datetime]  # strictly UTC common minutes (sorted, 1-min step)
    # gm_records[t_idx] -> dict[station_id, np.ndarray([N, E, Z, MLT, MLAT, DECL, SZA])]
    gm_records: List[Dict[str, np.ndarray]]
    # omni_array shape (L, 8): [SYMH, BX, BY, BZ, BT, DynP, NP, FS]
    omni_array: np.ndarray
    gm_total_minutes: int
    omni_total_minutes: int
    gm_sha256: str
    omni_sha256: str


@dataclass
class EventTimeAudit:
    """Table 1 metadata from event-times.csv (ONLY for audit & post-hoc pre/post stratification)."""

    event_id: int
    t0_utc: datetime
    kind: str
    delta_p_over_p: float


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_gm_text(text: str) -> Tuple[Dict[datetime, Dict[str, np.ndarray]], str]:
    """Parse SuperMAG ASCII file text into {utc_datetime: {stid: array(7)}}.

    Columns per station row: N, E, Z, MLT, MLAT, DECL, SZA.
    Values equal to 999999 (within 1.0) or NaN are converted to np.nan.
    Also extracts the header block (before ========) for acknowledgment audit.
    """
    lines = text.splitlines()
    sep_idx = None
    for idx, ln in enumerate(lines):
        if ln.startswith("========"):
            sep_idx = idx
            break
    if sep_idx is None:
        raise ValueError("SuperMAG file missing ======== separator line.")

    header_text = "\n".join(lines[:sep_idx])
    records: Dict[datetime, Dict[str, np.ndarray]] = {}
    i = sep_idx + 1
    n_lines = len(lines)
    while i < n_lines:
        ln = lines[i].strip()
        if not ln:
            i += 1
            continue
        parts = ln.split()
        if len(parts) != 7:
            raise ValueError(f"Unexpected SuperMAG record header at line {i}: {ln!r}")
        yr, mo, dy, hr, mt, sc, stnum = (int(x) for x in parts)
        ts = datetime(yr, mo, dy, hr, mt, sc)
        st_map: Dict[str, np.ndarray] = {}
        for _ in range(stnum):
            i += 1
            sp = lines[i].strip().split()
            stid = sp[0]
            vals = np.empty(7, dtype=np.float64)
            for k in range(7):
                v = float(sp[k + 1])
                if math.isnan(v) or abs(v - MISSING_SENTINEL) < 1.0:
                    vals[k] = np.nan
                else:
                    vals[k] = v
            st_map[stid] = vals
        records[ts] = st_map
        i += 1
    return records, header_text


def _parse_omni_text(text: str) -> Dict[datetime, np.ndarray]:
    """Parse OMNI 1-min ASCII file into {utc_datetime: array(8)}.

    Columns: SYMH(nT), BX(nT), BY(nT), BZ(nT), BT(nT), DynP(nPa), NP(#/cm3), FS(km/s).
    Note: Header does not specify GSM for BZ; treat strictly as archived Bz.
    """
    records: Dict[datetime, np.ndarray] = {}
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("%"):
            continue
        parts = s.split()
        if len(parts) < 14:
            raise ValueError(f"Unexpected OMNI row with {len(parts)} cols: {s!r}")
        yr, mo, dy, hr, mt, sc = (int(x) for x in parts[:6])
        ts = datetime(yr, mo, dy, hr, mt, sc)
        vals = np.empty(8, dtype=np.float64)
        for k in range(8):
            v = float(parts[6 + k])
            if math.isnan(v) or abs(v - MISSING_SENTINEL) < 1.0:
                vals[k] = np.nan
            else:
                vals[k] = v
        records[ts] = vals
    return records


def extract_clean_supermag_acknowledgment(header_text: str) -> str:
    """Extract SuperMAG acknowledgment and provisional-data notice WITHOUT personal contact info."""
    lines = header_text.splitlines()
    ack_lines: List[str] = []
    in_ack = False
    for ln in lines:
        if ln.strip().startswith("For the ground magnetometer data we gratefully acknowledge:"):
            in_ack = True
        if in_ack:
            if ln.strip().startswith("Data formatting information:"):
                break
            if "Comments, questions or suggestions" in ln:
                break
            ack_lines.append(ln.rstrip())
    return "\n".join(ack_lines).strip()


def assign_chronological_split(year: int) -> str:
    if 2011 <= year <= 2013:
        return "train"
    if year == 2014:
        return "val"
    if 2015 <= year <= 2017:
        return "test"
    raise ValueError(f"Unexpected event year outside 2011-2017: {year}")


def _read_event_bytes(data_source: str, event_name: str) -> Tuple[bytes, bytes]:
    """Read raw bytes of ground_magnetometers and OMNI files from zip or extracted dir."""
    gm_rel = f"{event_name}/ground_magnetometers/{event_name}_ground_magnetometers.txt"
    om_rel = f"{event_name}/{event_name}_OMNI_1MIN.txt"

    if os.path.isfile(data_source) and data_source.lower().endswith(".zip"):
        with zipfile.ZipFile(data_source, "r") as zf:
            gm_bytes = zf.read(f"{ARCHIVE_PREFIX}/{gm_rel}")
            om_bytes = zf.read(f"{ARCHIVE_PREFIX}/{om_rel}")
        return gm_bytes, om_bytes

    if os.path.isdir(data_source):
        # Support either data/ directly or root containing main/all_events/data/
        cand_dirs = [
            data_source,
            os.path.join(data_source, ARCHIVE_PREFIX),
            os.path.join(data_source, "all_events", "data"),
        ]
        for base in cand_dirs:
            gm_path = os.path.join(base, gm_rel)
            om_path = os.path.join(base, om_rel)
            if os.path.isfile(gm_path) and os.path.isfile(om_path):
                with open(gm_path, "rb") as f:
                    gm_bytes = f.read()
                with open(om_path, "rb") as f:
                    om_bytes = f.read()
                return gm_bytes, om_bytes
        raise FileNotFoundError(
            f"Could not find {gm_rel} and {om_rel} under {data_source}"
        )

    raise ValueError(f"Unsupported data_source (must be .zip or directory): {data_source}")


def load_all_events(data_source: str) -> Tuple[List[RawEventData], str]:
    """Load all 37 events strictly on UTC common minutes.

    Returns (events_list, clean_supermag_acknowledgment_text).
    """
    events: List[RawEventData] = []
    ack_text = ""

    for ev_id in range(1, 38):
        ev_name = f"event_{ev_id:02d}"
        gm_bytes, om_bytes = _read_event_bytes(data_source, ev_name)
        gm_sha = sha256_bytes(gm_bytes)
        om_sha = sha256_bytes(om_bytes)

        gm_map, header_text = _parse_gm_text(gm_bytes.decode("utf-8", errors="replace"))
        if not ack_text:
            ack_text = extract_clean_supermag_acknowledgment(header_text)
        om_map = _parse_omni_text(om_bytes.decode("utf-8", errors="replace"))

        common_ts = sorted(set(gm_map.keys()) & set(om_map.keys()))
        if not common_ts:
            raise ValueError(f"{ev_name}: empty UTC common minute intersection.")

        year = common_ts[0].year
        split = assign_chronological_split(year)

        gm_list = [gm_map[ts] for ts in common_ts]
        omni_arr = np.stack([om_map[ts] for ts in common_ts], axis=0)

        events.append(
            RawEventData(
                event_id=ev_id,
                event_name=ev_name,
                split=split,
                year=year,
                timestamps=common_ts,
                gm_records=gm_list,
                omni_array=omni_arr,
                gm_total_minutes=len(gm_map),
                omni_total_minutes=len(om_map),
                gm_sha256=gm_sha,
                omni_sha256=om_sha,
            )
        )

    # Sanity verify chronological event split counts (18 / 8 / 11)
    split_counts = {
        s: sum(1 for e in events if e.split == s) for s in ("train", "val", "test")
    }
    if split_counts != {"train": 18, "val": 8, "test": 11}:
        raise RuntimeError(f"Unexpected split counts: {split_counts}")

    return events, ack_text


def load_event_times_audit(csv_path: str) -> Dict[int, EventTimeAudit]:
    """Load Table 1 event-times.csv STRICTLY for timestamp verification and post-hoc stratification.

    MUST NEVER be passed into feature construction or model training.
    """
    out: Dict[int, EventTimeAudit] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ev_id = int(row["id"])
            t0 = datetime.strptime(f"{row['date']} {row['utc']}", "%Y/%m/%d %H:%M:%S")
            out[ev_id] = EventTimeAudit(
                event_id=ev_id,
                t0_utc=t0,
                kind=row["kind"].strip(),
                delta_p_over_p=float(row["deltaP_over_P"]),
            )
    return out
