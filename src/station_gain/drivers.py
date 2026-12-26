"""Post-event driver classification from public interval catalogs.

The classification is intentionally small and dependency-free.  Catalog
intervals use UTC hours, including fractional hours, and half-open bounds ``[start, stop)``.
"""


def classify(hour, intervals):
    """Return the driver class for the 6-hour lookback ending at *hour*.

    For an integer UTC *hour*, the six-hour lookback covers the six hourly
    bins from ``hour - 5`` through ``hour`` inclusive, represented as the
    half-open window ``[hour - 5, hour + 1)``.

    ``sheath`` and ``ejecta`` are both ICME-related.  A contact with both an
    ICME-related interval and a ``stream`` interval yields ``"mixed"``; only
    ICME-related contact yields ``"icme"``; only stream contact yields
    ``"stream"``; otherwise the result is ``"unknown"``.

    Intervals that are empty or use an unrecognized kind are
    ignored rather than treated as a match.
    """
    kinds = {kind for start, stop, kind in intervals
             if start < stop and start < hour+1 and stop > hour-5}
    i = bool(kinds & {'sheath', 'ejecta'})
    h = 'stream' in kinds
    return ('unknown', 'icme', 'stream', 'mixed')[int(i) + 2*int(h)]
