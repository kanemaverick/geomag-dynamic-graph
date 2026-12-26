"""Stable cut selection across recent validation years."""

UP = ("early", "hits")
DOWN = ("false", "raw_bad", "g_false", "other_false")
MAX_RAW = 104


def select(rows, span=3, margin=0):
    if not rows or span <= 0:
        return None
    years = sorted({r["year"] for r in rows}, reverse=True)[:span]
    years.sort()
    by_year = {y: {} for y in years}
    for r in rows:
        y, c = r["year"], r["cut"]
        if y not in by_year:
            continue
        if c in by_year[y]:
            raise ValueError("duplicate year-cut")
        by_year[y][c] = r
    common = set.intersection(*(set(by_year[y]) for y in years))
    best = best_key = None
    for c in common:
        rs = [by_year[y][c] for y in years]
        if any(r["raw"] > MAX_RAW for r in rs):
            continue
        if any(r[k] < 0 for r in rs for k in UP):
            continue
        if any(r[k] > 0 for r in rs for k in DOWN):
            continue
        net = -sum(r["false"] for r in rs)
        if net < margin:
            continue
        key = (sum(r["early"] for r in rs), sum(r["hits"] for r in rs),
               net, -sum(r["raw"] for r in rs), c)
        if best_key is None or key > best_key:
            best_key, best = key, c
    return best


def self_check():
    def r(year, cut, **kw):
        d = dict(year=year, cut=cut, early=1, hits=1, false=-1,
                 raw_bad=0, g_false=0, other_false=0, raw=10)
        d.update(kw)
        return d

    # Old year excluded.
    assert select([r(2020, 1.0, raw=999), r(2021, 1.0),
                   r(2022, 1.0), r(2023, 1.0)]) == 1.0

    # Failing year removes cut.
    assert select([r(2021, 1.0, early=-1), r(2022, 1.0)]) is None
    assert select([r(2021, 1.0, early=2), r(2022, 1.0)]) == 1.0
    assert select([r(2021, 1.0, g_false=1, other_false=-2)]) is None

    # Grouping requires same cut every year.
    assert select([r(2022, 1.0, early=9), r(2022, 2.0),
                   r(2023, 2.0)]) == 2.0

    # Tie-break prefers larger cut.
    assert select([r(2021, 1.0), r(2022, 1.0),
                   r(2021, 2.0), r(2022, 2.0)]) == 2.0

    # Boundaries: raw 104 allowed, margin inclusive.
    rows = [r(2022, 1.0, raw=104), r(2023, 1.0, raw=104, false=-2)]
    assert select(rows, margin=3) == 1.0
    assert select(rows, margin=4) is None
    assert select([r(2022, 1.0, raw=105), r(2023, 1.0)]) is None
    assert select([r(2020, 1.0), r(2021, 1.0)], span=1) == 1.0
    assert select([r(2020, 1.0)], span=0) is None

    # Duplicate year-cut rejected.
    try:
        select([r(2022, 1.0), r(2022, 1.0), r(2023, 1.0)])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate year-cut")
    return True
