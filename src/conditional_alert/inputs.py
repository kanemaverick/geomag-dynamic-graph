"""Causal inputs and outcome boundaries. Original column numbers denote semantics."""
from __future__ import annotations

import calendar
import hashlib
import json
from dataclasses import dataclass
from typing import Sequence

import numpy as np

W = (*range(25), *range(35, 39))
M = tuple(range(43, 49))
S = (*range(25, 35), *range(39, 43))
LX = (6, 9, 14, 16, 22, 43, 45, 47, 25, 27, 29, 41)
SEMANTIC = tuple(range(49))
ACTIVE = {"W": W, "M": W + M, "S": W + M + S}
ARMS = {"00": ("M", "M"), "10": ("S", "M"), "01": ("M", "S"),
        "11": ("S", "S"), "W/W": ("W", "W")}
LEADS = (-1, 0, 1, 2, 3, 4, 99)  # 99 = no event in [-1,4]
TOL = 1e-10


class Invalid(ValueError):
    """Quarantine this dependency, never turn it into zero probability."""


def require(ok, message):
    if not ok:
        raise Invalid(message)


def finite(*values):
    for value in values:
        require(np.isfinite(value).all(), "non-finite value")


def digest(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def array_hash(**fields) -> str:
    """Hash ordered, typed, shaped values, independent of file container and mtime."""
    h = hashlib.sha256()
    for name in sorted(fields):
        a = np.asarray(fields[name])
        require(a.dtype.kind in "biufM", "unsupported fingerprint dtype")
        if a.dtype.kind == "f":
            finite(a)
        a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
        h.update(json.dumps([name, str(a.dtype), a.shape]).encode() + b"\0")
        h.update(a.view("u1"))
    return h.hexdigest()


def check_hash(value):
    require(isinstance(value, str) and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value.lower()), "invalid SHA-256")


def calendar_hours(year: int) -> int:
    require(2012 <= year <= 2021, "outside approved development calendar")
    return 24 * (365 + int(calendar.isleap(year)))


def clock(year: int):
    t = np.arange(61, calendar_hours(year) - 2, dtype="i4")
    return t, np.datetime64(str(year), "h") + t.astype("timedelta64[h]")


def phase(c: int, year: int, split: str) -> str:
    """A validation score can also be exported as a forward score with distinct metadata."""
    require(2012 <= c <= 2019, "fit cutoff outside development")
    calendar_hours(year)
    if split == "forward" and year == c + 1 and year <= 2019:
        return f"B{year}"
    if c >= 2013 and ((split == "val" and year == c + 1) or
                      (split == "eval" and year == c + 2)):
        return f"F{c + 2}"
    if split == "fit" and year <= c:
        return "B2013" if c == 2012 else f"F{c + 2}"
    raise Invalid(f"wrong year or cutoff for {split}: C={c}, year={year}")


def take_order(slot_ids: Sequence[int]):
    """Column take order to recover legacy43_m6. No inference from width."""
    ids = tuple(slot_ids)
    require(len(ids) == 49 and all(isinstance(k, (int, np.integer)) for k in ids)
            and sorted(ids) == list(SEMANTIC), "49 unique semantic identifiers required")
    return np.argsort(ids)


def canonical(x_std, slot_ids: Sequence[int], w_std=None):
    """Resolve physical layout BEFORE masking."""
    order = take_order(slot_ids)
    x = np.asarray(x_std, dtype="f8")
    require(x.ndim == 2 and x.shape[1] == 49, "expected [N,49]")
    finite(x)
    require((np.abs(x) <= 8).all(), "X outside standardized range")
    x = np.ascontiguousarray(x[:, order])
    if w_std is not None:
        w = np.asarray(w_std, dtype="f8")
        require(w.shape == (len(x), 29) and np.allclose(x[:, W], w, atol=TOL, rtol=0),
                "W_std and mapped weather slots disagree")
    return x


def masked(x, view):
    require(view in ACTIVE, "unknown view")
    out = np.zeros_like(x)
    cols = ACTIVE[view]
    out[:, cols] = x[:, cols]
    return out


def _vector(v, n, kind, name):
    v = np.asarray(v)
    require(v.shape == (n,) and v.dtype.kind in kind, "invalid " + name)
    finite(v)
    return v


@dataclass(frozen=True, slots=True)
class Visible:
    """Only forecast-time data. No truth, eligibility, future field, gate or labels."""
    x: np.ndarray    # canonical standardized 49 slots
    D: np.ndarray    # visible Dst(t-2), raw nT
    L: np.ndarray    # standardized [abs(dst1), coupling, pressure]

    def __post_init__(self):
        n = len(self.x)
        for key, shape in (("x", (n, 49)), ("D", (n,)), ("L", (n, 3))):
            a = np.asarray(getattr(self, key), dtype="f8", order="C")
            require(a.shape == shape, "bad visible shape " + key)
            finite(a)
            if key != "D":
                require((np.abs(a) <= 8).all(), "unscaled visible features")
            object.__setattr__(self, key, a)

    def take(self, rows):
        return Visible(self.x[rows], self.D[rows], self.L[rows])


@dataclass(frozen=True, slots=True)
class Training:
    """Complete, eligible, pre-expansion rows. Distinct event keys include the year."""
    v: Visible
    year: np.ndarray
    t: np.ndarray
    Z: np.ndarray
    lead: np.ndarray

    def __post_init__(self):
        n = len(self.v.D)
        for key in ("year", "t", "Z", "lead"):
            a = _vector(getattr(self, key), n, "iuf" if key == "Z" else "i", key)
            object.__setattr__(self, key, a.astype("f8" if key == "Z" else "i8"))
        require(np.isin(self.lead, LEADS).all(), "non-protocol lead")
        require((self.v.D > -50).all(), "ineligible D")
        require(np.array_equal(self.Z <= -50, self.lead == -1), "Z and stale disagree")
        key = self.year * 10000 + self.t
        require((np.diff(key) > 0).all(), "duplicate or unordered training clock")
        for y in np.unique(self.year):
            t = self.t[self.year == y]
            require((t >= 61).all() and (t + 4 < calendar_hours(int(y))).all(),
                    "incomplete training follow-up")

    def events(self, select):
        require(not (select & (self.lead == 99)).any(), "no event has no event ID")
        return int(np.unique((self.year * 10000 + self.t + self.lead)[select]).size)

    def take(self, rows):
        return Training(self.v.take(rows), self.year[rows], self.t[rows],
                        self.Z[rows], self.lead[rows])


def combine(parts: Sequence[Training]):
    cat = np.concatenate
    v = Visible(*(cat([getattr(d.v, name) for d in parts]) for name in ("x", "D", "L")))
    return Training(v, *(cat([getattr(d, name) for d in parts])
                         for name in ("year", "t", "Z", "lead")))
