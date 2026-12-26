"""Annual review for geomagnetic early-warning candidates."""

YEARS = set(range(2015, 2025))


def review(rows):
    """Compare candidate annual differences against the reference."""
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    seen = set()
    data = []
    for row in rows:
        year = row["year"]
        if year in seen:
            raise ValueError("duplicate year")
        if year not in YEARS:
            raise ValueError("year out of range")
        seen.add(year)
        if row["false"] != row["g_false"] + row["other_false"]:
            raise ValueError("false mismatch")
        data.append(row)
    if seen != YEARS:
        raise ValueError("missing years")

    early = [row["early"] for row in data]
    gain_years = sum(value > 0 for value in early)
    loss_years = sum(value < 0 for value in early)
    fail_years = len({
        row["year"] for row in data
        if (row["early"] < 0 or row["hits"] < 0 or row["raw_bad"] > 0
            or row["g_false"] > 0 or row["other_false"] > 0)
    })
    total_early = sum(early)
    wins = 0
    for mask in range(1 << len(data)):
        total = 0
        for i, value in enumerate(early):
            total += -value if (mask >> i) & 1 else value
        if total >= total_early:
            wins += 1
    return {
        "gain_years": gain_years,
        "loss_years": loss_years,
        "fail_years": fail_years,
        "passed": gain_years >= 2 and fail_years == 0,
        "worst_early": min(early),
        "max_false": max(row["false"] for row in data),
        "min_leave": min(total_early - value for value in early),
        "p_flip": wins / (1 << len(data)),
    }


def _rows(early):
    return [
        {"year": year, "early": value, "hits": 0, "false": 0,
         "raw_bad": 0, "g_false": 0, "other_false": 0}
        for year, value in zip(range(2015, 2025), early)
    ]


def self_check():
    """Check a passing case and a grouped-false-alarm counterexample."""
    good = review(_rows([1] * 10))
    assert good["gain_years"] == 10 and good["loss_years"] == 0
    assert good["fail_years"] == 0 and good["passed"] is True
    assert good["worst_early"] == 1 and good["max_false"] == 0
    assert good["min_leave"] == 9 and good["p_flip"] == 1 / 1024
    rows = _rows([1] * 10)
    rows[0].update({"g_false": 1, "other_false": -2, "false": -1})
    bad = review(rows)
    assert bad["gain_years"] == 10 and bad["fail_years"] == 1
    assert bad["max_false"] == 0 and bad["passed"] is False
    return True


if __name__ == "__main__":
    self_check()
