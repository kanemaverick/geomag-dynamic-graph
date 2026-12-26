"""Forward-only folds. Keep private prediction files outside the repository."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
from geo_inputs import SRC, VIEWS, blocks
from dual import fit_fold

sys.path.insert(0, str(SRC / 'uncertain_alert'))
from reasons import audit


def metrics(f, active, rule):
    raw = f['issue'][active].tolist()
    hits, false, outside, blocked = audit(f['events'].tolist(), raw, rule)
    gate = set(f['issue'][f['gate']].tolist())
    return dict(n=len(f['events']), raw=len(raw), raw_bad=len(outside), hits=len(hits),
                missed=len(f['events'])-len(hits), early=sum(t > 0 for t in hits.values()),
                two=sum(t == 2 for t in hits.values()), false=len(false),
                g_false=len(false & gate), other_false=len(false-gate), blocked=len(blocked))


def choose(f, scores):
    assert len(scores) == len(f['issue']) and np.isfinite(scores).all()
    choices = np.r_[np.unique(scores)[-104:], 2.]
    best = None
    for threshold in choices:
        active = scores >= threshold
        if active.sum() > 104:
            continue
        row = metrics(f, active, 'cool3')
        if row['false'] <= 10:
            key = (row['early'], row['hits'], -row['false'], -row['raw'], float(threshold))
            if best is None or key > best[0]:
                best = (key, row)
    return best[0][-1], best[1]


def train(qc, cache, out, start, stop):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    data = []
    for test in blocks(qc, cache, stop):
        year = test['year']
        if year >= start:
            val = data[-1]
            for view in VIEWS:
                file = out / f'fold_{year}_{view}.npz'
                if file.exists():
                    with np.load(file, allow_pickle=False) as z:
                        predictions = {key: z[key] for key in z.files}
                else:
                    predictions = dict(fit_fold(data[:-1], val, test, view))
                    tmp = file.with_suffix('.tmp.npz')
                    np.savez(tmp, **predictions)
                    tmp.replace(file)
                for name, scores in predictions.items():
                    a, b = np.split(scores, [len(val['y'])])
                    threshold, row = choose(val, a)
                    assert len(b) == len(test['issue']) and np.isfinite(b).all()
                    active = b >= threshold
                    for rule in ('cool3', 'merge24'):
                        records.append(dict(year=year, model=name+'_'+view, rule=rule,
                                            val_false=row['false'], val_raw=row['raw'],
                                            threshold=threshold, **metrics(test, active, rule)))
                print(year, view, len(records), flush=True)
                temp = out / 'progress.tmp'
                temp.write_text(json.dumps(dict(year=year, view=view, done=len(records)//2,
                                                updated=time.time())), encoding='utf-8')
                temp.replace(out / 'progress.json')
                pd.DataFrame(records).to_csv(out / f'annual_{start}.csv', index=False,
                                             lineterminator='\n')
        data.append(test)


if __name__ == '__main__':
    qc, cache, out = map(Path, sys.argv[1:4])
    start, stop = map(int, sys.argv[4:])
    assert (start, stop) in ((2015, 2021), (2022, 2024))
    train(qc, cache, out, start, stop)
