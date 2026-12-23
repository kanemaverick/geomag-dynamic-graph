"""归档管理者用。核对原表或重新导出无损预测包，课堂计算无需原表。"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import numpy as np

ORIGINAL = "4fc8e07a47663c18a8b1a7b82158b497aea0790996b07ebd22bc2f45b4d74879"
MODELS = ("persistence", "obrien_mcpherron_2000", "ridge_dst_sw", "mlp_dst_sw",
          "nograph_station_gru", "gnn_identity", "gnn_static_geo",
          "gnn_dynamic_perm", "gnn_dynamic_obs")
SEEDS = (42, 123, 456)
GRID = np.arange("2023-01-01T00", "2025-01-01T00", dtype="datetime64[h]")
HOURS = GRID[59:-3]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def read_predictions(source):
    """核对 27 个预测流的每一行。共用标签仅在确认完全相等后存一份。"""
    require(sha(source) == ORIGINAL, "归档预测 SHA-256 不匹配")
    keys = {str(t)+":00:00Z": i for i,t in enumerate(HOURS)}
    pred = np.full((9, 3, len(keys), 3), np.nan)
    obs = [None] * len(keys)
    seen = np.zeros(pred.shape[:3], bool)
    with gzip.open(source, "rt", encoding="utf-8", newline="") as f:
        it = csv.reader(f)
        require(next(it) == "time_utc obs_t obs_h1 obs_h2 obs_h3 model seed pred_h1 pred_h2 pred_h3".split(),
                "列名不匹配")
        for r in it:
            i = keys[r[0]]
            j = MODELS.index(r[5]), SEEDS.index(int(r[6])), i
            require(not seen[j], "重复预测行")
            seen[j] = True
            truth = tuple(map(float, r[1:5]))
            if obs[i] is None:
                obs[i] = truth
            require(obs[i] == truth, "同一时刻的观测有冲突")
            pred[j] = r[7:10]
    require(seen.all() and np.isfinite(pred).all(), "缺少模型、种子或预测时刻")
    obs = np.asarray(obs)
    require(np.isfinite(obs).all() and np.array_equal(obs[:-1,1:], obs[1:,:-1]), "标签不连续")
    dst = np.r_[obs[:,0], obs[-1,1:]]
    np.testing.assert_array_equal(dst, dst.astype("<i2"))
    return pred, dst.astype("<i2")


def decimal_parts(x):
    """保存十进制整数和小数位数。每次试除都须精确恢复原 float64 值。"""
    mantissa = np.zeros(x.shape, "<i4")
    digits = np.zeros(x.shape, "u1")
    todo = np.ones(x.shape, bool)
    for d in range(16):
        scale = 10**d
        value = np.rint(x * scale)
        fits = todo & (np.abs(value) <= np.iinfo("i4").max) & (value / scale == x)
        mantissa[fits], digits[fits] = value[fits], d
        todo[fits] = False
        if not todo.any():
            break
    require(not todo.any(), "存在无法无损编码的预测")
    return mantissa, digits


def export(source, dest):
    pred, dst = read_predictions(source)
    lookup = np.empty((9, 3), "u1")
    streams = []
    for j in np.ndindex(9, 3):
        for k, stream in enumerate(streams):
            if np.array_equal(pred[j], stream):
                lookup[j] = k
                break
        else:
            lookup[j] = len(streams)
            streams.append(pred[j])
    integer, decimals = decimal_parts(np.stack(streams))
    with dest.open("wb") as f:
        np.savez_compressed(f, models=MODELS, seeds=SEEDS, start=HOURS, dst=dst,
                            integer=integer, decimals=decimals, lookup=lookup)
    verify(dest, pred, dst)


def verify(dest, pred, dst):
    with np.load(dest, allow_pickle=False) as z:
        require(z["models"].tolist() == list(MODELS) and z["seeds"].tolist() == list(SEEDS),
                "模型或种子顺序错误")
        np.testing.assert_array_equal(z["start"], HOURS)
        np.testing.assert_array_equal(z["dst"], dst)
        streams = z["integer"] / (10 ** z["decimals"].astype(np.int64))
        recovered = streams[z["lookup"]]
    np.testing.assert_array_equal(recovered, pred)
    print(f"PASS {pred.size//3:,} rows, {pred.size:,} predictions, max abs error 0 nT")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="原始 predictions_test.csv.gz")
    parser.add_argument("--output", type=Path, help="另存为新 NPZ 文件。默认只读核对随包文件")
    args = parser.parse_args()
    if args.output is None:
        verify(Path(__file__).with_name("forecast.npz"), *read_predictions(args.source))
    else:
        require(not args.output.exists(), "请指定尚不存在的输出文件")
        export(args.source, args.output)
