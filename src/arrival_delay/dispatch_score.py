"""Evaluate strictly on the dispatch clock, including stale reports."""
import numpy as np
from timeaudit import audit

RULES = ('cool3', 'merge24')


class Calendar:
    def __init__(self, a, d):
        self.a, self.d = a, d
        self.issued = a['issue']
        self.events = set(map(int, a['events']))
        self.gate = set(self.issued[a['gate']])
        self.window = {e-i for e in self.events for i in range(3)}
        self.stale = {e+i for e in self.events for i in range(1, d+1)}
        self.eligible = {e for e in self.events if {e-1, e-2} & self.gate}

    def score(self, mask, rule, verify=False):
        actual = self.issued[mask].tolist()
        groups = []
        for t in actual:
            if rule == 'cool3':
                if not groups or t-groups[-1][0] >= 3:
                    groups.append([t])
            elif not groups or t > groups[-1][-1]+24:
                groups.append([t])
            else:
                groups[-1].append(t)
        remaining = self.events.copy()
        leads, false = {}, set()
        for group in groups:
            for t in group:
                e = next((t+h for h in range(3) if t+h in remaining), None)
                if e is not None:
                    remaining.remove(e)
                    leads[e] = e-t
                    break
            else:
                false.add(group[0])
        bad = set(actual)-self.window
        if verify:
            other = audit(sorted(self.events), self.a['ix'][mask].tolist(), self.d, rule)
            assert (leads, sorted(false), sorted(bad)) == other
        assert set(actual) & self.stale <= bad
        early = {e for e, h in leads.items() if h >= 1}
        counts = dict(n=len(self.events), hours=len(mask), g_hours=len(self.gate),
                      opportunities=len(self.eligible), g_early=sum(e-leads[e] in self.gate for e in early),
                      raw=len(actual), raw_bad=len(bad), stale=len(bad & self.stale),
                      issued=len(groups), hits=len(leads), missed=len(remaining), early=len(early),
                      two=sum(h == 2 for h in leads.values()), false=len(false),
                      g_false=len(false & self.gate), other_false=len(false-self.gate))
        return counts, leads, false
