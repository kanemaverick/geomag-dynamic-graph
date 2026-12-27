CUTS = (0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8)

def _row(year, cut, early=0, hits=0, false=0, raw=50, raw_bad=0, g_false=0, other_false=0):
    return {'year': year, 'cut': cut, 'raw': raw, 'early': early, 'hits': hits,
            'false': false, 'raw_bad': raw_bad, 'g_false': g_false,
            'other_false': other_false}

def oracle(rows, year, model):
    if model not in ('one', 'three', 'reserve') or not (2015 <= year <= 2025):
        return -1.0
    need = [year - 1] if model == 'one' else list(range(max(2014, year - 3), year))
    by_year = {y: {} for y in need}
    for r in rows:
        y = r.get('year')
        if y not in by_year:
            continue
        c = r.get('cut')
        if c not in CUTS or c in by_year[y]:
            return -1.0
        by_year[y][c] = r
    for y in need:
        if len(by_year[y]) != 7:
            return -1.0
    best = None
    for c in CUTS:
        ok = True
        se = sh = sf = sr = 0
        for y in need:
            r = by_year[y][c]
            if any(k not in r for k in ('early', 'hits', 'false', 'raw', 'raw_bad', 'g_false', 'other_false')):
                return -1.0
            if (r['early'] < 0 or r['hits'] < 0 or r['false'] > 0 or
                r['raw_bad'] > 0 or r['g_false'] > 0 or r['other_false'] > 0 or
                r['raw'] > 104):
                ok = False
                break
            se += r['early']
            sh += r['hits']
            sf += r['false']
            sr += r['raw']
        if not ok or (model == 'reserve' and sf > -1):
            continue
        key = (se, sh, -sf, -sr, c)
        if best is None or key > best[0]:
            best = (key, c)
    return -1.0 if best is None else float(best[1])

def self_check():
    # Future validation years must not change the result.
    rows = []
    for y in (2015, 2016, 2017):
        for c in CUTS:
            rows.append(_row(y, c, early=(30 if c == 0.5 else 0), hits=1, raw=40))
    for y in (2018, 2019):
        for c in CUTS:
            rows.append(_row(y, c, early=(1000 if c == 0.8 else 0), hits=1, raw=40))
    assert oracle(rows, 2018, 'three') == 0.5

    # One bad year disqualifies a cut.
    rows = []
    for y in (2015, 2016, 2017):
        for c in CUTS:
            rows.append(_row(y, c, early=(100 if c == 0.8 else 5 if c == 0.5 else 0),
                             hits=1, false=(1 if y == 2016 and c == 0.8 else 0), raw=40))
    assert oracle(rows, 2018, 'three') == 0.5

    # No eligible cut returns -1.0.
    rows = [_row(2017, c, early=-1) for c in CUTS]
    assert oracle(rows, 2018, 'one') == -1.0

    # Reserve also needs a total false reduction.
    rows = []
    for y in (2015, 2016, 2017):
        for c in CUTS:
            rows.append(_row(y, c, early=(10 if c == 0.5 else 0), false=0))
    assert oracle(rows, 2018, 'three') == 0.5
    assert oracle(rows, 2018, 'reserve') == -1.0
    return True
