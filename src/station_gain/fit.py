"""One CPU thread. Use a fresh private output directory for fitted objects."""
import sys
from pathlib import Path
import joblib
import torch
from models import segment, train, predict
import numpy as np


if __name__ == '__main__':
    torch.set_num_threads(1)
    qc, dest = map(Path, sys.argv[1:])
    dest.mkdir(exist_ok=True, parents=True)
    model = train(segment(qc, 2012, 2022))
    joblib.dump(model, dest/'fit.joblib')
    val = segment(qc, 2022, 2023)
    np.savez(dest/'val.npz', **predict(val, model))
    print('validation scores ready')
