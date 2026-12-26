"""Causal watch and upgrade rules. Only the scorer below sees outcomes."""
import numpy as np
from escalate import replay
from alarm_audit import audit
from fit_batch import freeze

WATCH = ('keep', 'low', 'later', 'middle', 'confirm')
BOOST = ('normal', 'level', 'rise', 'joint', 'switch')


def grid(rule):
    for watch in WATCH:
        for mode in BOOST if rule == 'cool3' else ['normal']:
            yield watch+'_'+mode, watch, mode, 'pool'
    if rule == 'cool3':
        yield 'old_joint', 'low', 'joint', 'old'


def hold(df, p, watch):
    s, m, l = p[:, 1:].T
    low = s < .2
    if watch == 'confirm':
        prior = np.r_[False, low[:-1] & (np.diff(df.t) == 1) & (np.diff(df.j) == 0)]
        return low & prior
    if watch == 'middle':
        return low & (m > s)
    if watch == 'later':
        return low & (m+l > s)
    if watch == 'keep':
        return np.zeros(len(df), bool)
    assert watch == 'low'
    return low


def raw_mask(df, base, ref, p, watch):
    mask = ref.copy()
    ix = df.row.to_numpy()[hold(df, p, watch)]
    mask[ix] &= ~base[ix]
    assert np.all(mask[ref & ~base])
    return mask


def emitted(a, df, mask, p, mode, lag):
    risk = {i: (*v[1:], True) for i, v in zip(df.row, p)}
    rows = np.flatnonzero(mask)
    times = (a['ix'][rows]+1+lag).tolist()
    scores = [risk.get(i, (0., 0., 0., False)) for i in rows]
    kept, raised = replay(times, scores, mode)
    sent = sorted(kept + raised)
    assert sorted(set(sent)) == sent and set(raised) <= set(sent) <= set(times)
    return times, sent, raised


def measure(a, df, mask, p, mode, rule, lag):
    gate = set(df.t+1+lag)
    events = set(a['events'])
    eligible = {e for e in events if {e-1, e-2} & gate}
    window = {e-h for e in events for h in range(3)}
    times = (a['ix'][mask]+1+lag).tolist()
    if rule == 'merge24' or mode == 'normal':
        ref, fa = freeze.replay(a['events'], a['ix'][mask], rule, lag)
        start = {t+1+lag for t in fa}
    if rule == 'merge24':
        assert mode == 'normal'
        lead, false, raised = ref, start, []
    else:
        _, sent, raised = emitted(a, df, mask, p, mode, lag)
        book = audit(sorted(events), sent)
        lead, false = book['lead'], set(book['false'])
        assert set(book['miss']) == events-set(lead)
        assert set(book['early']) == {e for e, h in lead.items() if h >= 1}
        # Cross-check against a separate event-first implementation.
        independent = {e: max(e-t for t in sent if 0 <= e-t <= 2)
                       for e in events if any(0 <= e-t <= 2 for t in sent)}
        assert independent == lead and false == set(sent)-{e-h for e, h in lead.items()}
        if mode == 'normal':
            assert lead == ref and false == start
    early = {e for e, h in lead.items() if h >= 1}
    possible = {e for e in events if {e-1, e-2} & set(times)}
    c = dict(n=len(events), opportunities=len(eligible), raw=len(times),
             raw_bad=len(set(times)-window), issued=len(lead)+len(false),
             hits=len(lead), missed=len(events)-len(lead), early=len(early),
             two=sum(v == 2 for v in lead.values()), false=len(false),
             g_false=len(false & gate), other_false=len(false-gate),
             upgrades=len(raised), upgrade_false=len(set(raised) & false),
             duplicate=len(false & window), blocked=len(possible-early) if rule == 'cool3' else 0)
    return c, lead, false, set(raised)
