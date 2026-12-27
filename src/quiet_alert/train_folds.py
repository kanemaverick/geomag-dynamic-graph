"""Train the chronological folds without accessing the 2023+ replay rows."""
from pathlib import Path
import sys
import joblib
import numpy as np
from signals import fit, pack, segment, split

YEARS = (*range(2015, 2022), 2023)


def train(qc, work):
    work.mkdir(parents=True, exist_ok=True)
    data = pack(segment(qc, 2012, 2023))
    np.savez(work/'historic.npz', **data)
    for year in YEARS:
        tr = split(data, 2012, year-1)
        assert tr['time'][tr['ix'][-1]+3] < np.datetime64(str(year-1))
        obj = fit(tr)
        joblib.dump(obj, work/f'model{year}.joblib')
        print(year, len(tr['ix']), len(tr['events']), flush=True)


if __name__ == '__main__':
    train(*map(Path, sys.argv[1:]))
