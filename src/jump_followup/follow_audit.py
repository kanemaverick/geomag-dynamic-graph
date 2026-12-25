"""Independent counting audit for Dst storm-onset labels after positive jumps.

Pure Python and side-effect free.  ``dst`` may be a one-dimensional Python
sequence or a one-dimensional numpy array.  ``jumps`` is a deduplicated
sequence of integer jump-hour indices, each with a complete 24-hour follow-up.

For each jump hour ``j`` this function checks:

* ``dst[j + 1]`` through ``dst[j + 24]`` are present and finite;
* the first crossing of ``-50`` in that window, if any, occurs at ``e``;
* the 24 hours immediately before ``e`` are all finite and strictly above
  ``-50``.

It returns ``e - j`` for a qualifying crossing, otherwise ``0``.  Incomplete
follow-up, out-of-range indices, and missing/non-finite data needed for an
audit raise an error instead of being silently treated as a negative.
"""

import math
import operator

_THRESHOLD = -50.0
_FOLLOW_UP_HOURS = 24
_PRIOR_HOURS = 24


class AuditError(ValueError, IndexError):
    """Raised when the supplied data cannot support a complete audit."""


def _validate_dst(dst):
    """Validate that dst is a one-dimensional numeric sequence and return len."""
    if dst is None or isinstance(dst, (str, bytes, bytearray)):
        raise AuditError("dst must be a one-dimensional sequence of numbers")

    ndim = getattr(dst, "ndim", None)
    if ndim is not None and ndim != 1:
        raise AuditError("dst must be one-dimensional")

    try:
        n = len(dst)
    except TypeError as exc:
        raise AuditError("dst must be a one-dimensional sequence of numbers") from exc

    for idx in range(n):
        value = dst[idx]
        if value is None or isinstance(
            value, (str, bytes, bytearray, list, tuple, dict, set, frozenset)
        ):
            raise AuditError(f"dst[{idx}] is not a numeric scalar")
        if getattr(value, "ndim", 0) not in (0, None):
            raise AuditError(f"dst[{idx}] is not a numeric scalar")
        try:
            float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AuditError(f"dst[{idx}] is not a numeric scalar") from exc

    return n


def _normalise_jumps(jumps):
    """Validate and return jump indices in their original input order."""
    if jumps is None or isinstance(jumps, (str, bytes, bytearray, dict, set, frozenset)):
        raise AuditError("jumps must be a sequence of integer indices")

    try:
        raw_jumps = list(jumps)
    except TypeError as exc:
        raise AuditError("jumps must be a sequence of integer indices") from exc

    result = []
    seen = set()
    for position, value in enumerate(raw_jumps):
        if isinstance(value, bool):
            raise AuditError(f"jumps[{position}] must be an integer index")
        try:
            jump = operator.index(value)
        except TypeError as exc:
            raise AuditError(f"jumps[{position}] must be an integer index") from exc
        if jump in seen:
            raise AuditError(f"jumps contains duplicate index {jump}")
        seen.add(jump)
        result.append(jump)

    return result


def _finite_value(dst, index, context):
    """Return dst[index] as a finite float, or raise for missing data."""
    value = dst[index]
    if value is None or isinstance(value, (str, bytes, bytearray)):
        raise AuditError(f"missing Dst value at index {index} ({context})")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AuditError(f"invalid Dst value at index {index} ({context})") from exc
    if not math.isfinite(number):
        raise AuditError(f"missing or non-finite Dst value at index {index} ({context})")
    return number


def audit(dst, jumps):
    """Audit first Dst <= -50 crossings following the given jump hours.

    Parameters
    ----------
    dst:
        One-dimensional hourly Dst sequence (Python sequence or numpy array).
    jumps:
        Deduplicated integer jump-hour indices with complete 24-hour follow-up.

    Returns
    -------
    list[int]
        For each jump ``j`` in input order, ``e - j`` for the first qualifying
        crossing ``e`` in ``j + 1 .. j + 24``, or ``0`` if there is no such
        crossing.  A crossing whose preceding 24 hours contain another value
        at or below ``-50`` is not a qualifying onset and yields ``0``.
    """
    n = _validate_dst(dst)
    jump_list = _normalise_jumps(jumps)
    results = []

    for j in jump_list:
        if j < 0 or j >= n:
            raise AuditError(f"jump index {j} is out of bounds for dst length {n}")

        last_index = j + _FOLLOW_UP_HOURS
        if last_index >= n:
            raise AuditError(
                f"jump index {j} lacks complete {_FOLLOW_UP_HOURS}-hour follow-up "
                f"(need index {last_index}, dst length is {n})"
            )

        # A complete follow-up is required even when an early crossing is found.
        follow_up = [
            _finite_value(dst, index, "post-jump follow-up")
            for index in range(j + 1, last_index + 1)
        ]

        event_offset = None
        for offset, value in enumerate(follow_up, start=1):
            if value <= _THRESHOLD:
                event_offset = offset
                break

        if event_offset is None:
            results.append(0)
            continue

        event_index = j + event_offset
        history_start = event_index - _PRIOR_HOURS
        if history_start < 0:
            raise AuditError(
                f"jump index {j} crosses at index {event_index}, but the preceding "
                f"{_PRIOR_HOURS} hours are out of bounds"
            )

        prior_is_clean = True
        for index in range(history_start, event_index):
            value = _finite_value(dst, index, "pre-crossing history")
            if value <= _THRESHOLD:
                prior_is_clean = False

        results.append(event_offset if prior_is_clean else 0)

    return results
