"""Pair all events. Net gains can hide gains unrelated to delay and losses."""
__all__ = ("compare", "self_check")

_ALLOWED_LEADS = frozenset((-1, 0, 1, 2))
_EARLY_MIN = 1
_FIELDS = (
    "on_early",
    "old_early",
    "new_early",
    "lost_by_delay",
    "restored",
    "other_gain",
    "lost_again",
    "retained",
)


def _check_table(name, table):
    if not isinstance(table, dict):
        raise TypeError(f"{name} 必须是完整字典")
    for event, lead in table.items():
        if type(lead) is not int:
            raise TypeError(f"{name}[{event!r}] 的提前量必须是整数")
        if lead not in _ALLOWED_LEADS:
            raise ValueError(
                f"{name}[{event!r}] 的提前量必须属于 -1, 0, 1, 2，收到 {lead!r}"
            )


def _check_same_keys(on, old, new):
    on_keys = set(on)
    old_keys = set(old)
    new_keys = set(new)
    if on_keys != old_keys or on_keys != new_keys:
        raise ValueError("on、old、new 的事件键集合必须完全相同")



def compare(on, old, new):
    """Count lead gains relative to delayed and punctual controls."""
    _check_table("on", on)
    _check_table("old", old)
    _check_table("new", new)
    _check_same_keys(on, old, new)

    result = {field: 0 for field in _FIELDS}
    for event in on:
        a = on[event] >= _EARLY_MIN
        b = old[event] >= _EARLY_MIN
        c = new[event] >= _EARLY_MIN

        if a:
            result["on_early"] += 1
        if b:
            result["old_early"] += 1
        if c:
            result["new_early"] += 1
        if a and not b:
            result["lost_by_delay"] += 1
        if a and not b and c:
            result["restored"] += 1
        if (not a) and (not b) and c:
            result["other_gain"] += 1
        if b and not c:
            result["lost_again"] += 1
        if b and c:
            result["retained"] += 1


    a, b, c = [{k for k, v in d.items() if v >= 1} for d in (on, old, new)]
    assert result == dict(on_early=len(a), old_early=len(b), new_early=len(c),
                          lost_by_delay=len(a-b), restored=len((a-b) & c),
                          other_gain=len(c-b-a), lost_again=len(b-c), retained=len(b & c))
    assert len(c)-len(b) == result['restored']+result['other_gain']-result['lost_again']
    return result


def self_check():
    assert not any(compare({}, {}, {}).values())
    r = compare(dict(a=2, b=1, c=-1, d=0), dict(a=0, b=2, c=0, d=1),
                dict(a=1, b=0, c=2, d=-1))
    assert r['restored'] == r['other_gain'] == 1
    assert r['lost_again'] == 2 and r['old_early'] == r['new_early']
    for args in [({}, {}, dict(a=0)), (dict(a=3),)*3, (dict(a=True),)*3]:
        try:
            compare(*args)
        except (ValueError, TypeError):
            continue
        raise AssertionError('Expected invalid inputs to fail')
