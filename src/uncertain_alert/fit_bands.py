"""Forward residuals and conditional timing scores. No current truth as input."""
from pathlib import Path
import sys
import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PRIOR = Path(__file__).resolve().parents[1]/'async_alert'
sys.path.insert(0, str(PRIOR))
from align_data import frame, save, YEARS, RULES, predict, signals, activate
from fit_async import design, classifier, probability

CASES = ('dst1','dst2','rotating','chain1','outage')
ARMS = ('station', 'wind')


def columns(x, arm):
    if arm == 'station':
        return x
    # Retain ALL wind terms (including the four at 35:39), drop only station inputs.
    return np.column_stack((x[:, :25], x[:, 35:39], x[:, 43:]))


def eligible(f):
    return f['ok'] & (f['d'] > 0)


def estimates(f, model, arm):
    use = eligible(f)
    x = design(f)[use]
    h = x[:, 0]
    age = f['d'][use]
    delta = np.clip(model.predict(columns(x, arm)), -30*age, 30*age)
    level = h+delta
    features = np.column_stack((level, delta, h, x[:,4], x[:,5], x[:,14],
                                x[:,15], x[:,22], age))
    return level, features


def fit_reg(x, y, arm):
    return make_pipeline(StandardScaler(), Ridge(alpha=10.)).fit(columns(x, arm), y)


def history(f, reg, arm):
    from lookahead import classify
    use = eligible(f)
    level, z = estimates(f, reg, arm)
    label = classify(f['events'], f['issue'][use], len(f['time'])-1)
    complete = label >= 0
    assert np.array_equal(label[complete] <= 2, f['y'][use][complete] >= 0)
    return (f['truth'][use]-level, f['d'][use], level, z, label)


def train(old, work):
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in CASES:
        blocks, pool = [], {arm: [] for arm in ARMS}
        for year in range(2012, 2026):
            if year <= 2023:
                f = frame(joblib.load(old/f'raw{year}.joblib'), case)
                use = eligible(f)
                blocks.append((design(f)[use], (f['truth']-f['history'][:, 0])[use]))
            if year == 2012:
                continue
            if year == 2013:
                x, y = blocks[0]
                pilot = {arm: fit_reg(x, y, arm) for arm in ARMS}
            if year < 2015:
                regs = pilot
            else:
                x, y = [np.concatenate(part) for part in zip(*blocks[:year-2013])]
                regs = dict(station=joblib.load(old/f'{case}_{year}.joblib')['ridge'],
                            wind=fit_reg(x, y, 'wind'))
                assert regs['station'][0].n_samples_seen_ == len(x)
            for arm in ARMS:
                if year >= 2015:
                    # Calibration includes forecast years 2013 through year-2 only.
                    sample = pool[arm][:year-2014]
                    assert len(sample) == year-2014
                    err, age, level, z, label = [np.concatenate(part) for part in zip(*sample)]
                    near_day = (label >= 0) & (label < 5)
                    target = (label[near_day] <= 2).astype(int)
                    phase = classifier(z[near_day], target)
                    obj = dict(model=regs[arm], phase=phase, calibration=(err, age, level))
                    joblib.dump(obj, work/f'{case}_{year}_{arm}.joblib')
                    rows.append(dict(case=case, year=year, arm=arm, last=year-2,
                                     train=len(x), calibration=len(level), timing=len(target),
                                     near=target.sum(), soon=(label==3).sum(), later=(label==4).sum()))
                if year <= 2023:
                    pool[arm].append(history(f, regs[arm], arm))
        print('Fitted', case, flush=True)
    save(rows, work/'folds.csv')


if __name__ == '__main__':
    train(*map(Path, sys.argv[1:]))
