"""Apply trained models with the original or one-hour-late station inputs."""
import sys
from pathlib import Path
import hashlib
import joblib
import numpy as np
import torch
from models import segment, predict


if __name__ == '__main__':
    torch.set_num_threads(1)
    qc, ext, dest = map(Path, sys.argv[1:])
    print('Locked validation SHA256', hashlib.sha256((dest/'thresholds.csv').read_bytes()).hexdigest())
    # Only use a trusted model produced by fit.py.
    model = joblib.load(dest/'fit.joblib')
    for period, p, start, stop in [('main', qc, 2023, 2025), ('extra', ext, 2025, 2026)]:
        a = segment(p, start, stop)
        for lag in (0, 1):
            scores = predict(a, model, lag)
            if lag:
                for key in before:
                    np.testing.assert_array_equal(before[key], scores[key])
            else:
                before = {k: v for k, v in scores.items() if 'base' in k}
            np.savez(dest/f'{period}{lag}.npz', **scores)
            print(period, lag, len(a['ix']), len(a['events']), flush=True)
