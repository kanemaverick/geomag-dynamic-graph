"""Helper for check.sh. No training, network, package installation or edits to release files."""
import csv
import ctypes
import gzip
import hashlib
import json
import platform
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
ZIP = BASE.parent / "distribution/release-26/evidence-full.zip"
DATA = BASE.parent / "study/data/hourly_qc.npz"
ZIP_SHA = "dacea15fbd8c0686c6e5485496f48dee0b72801779112aaa3199feb79e241f91"
DATA_SHA = "38f557e8b96798c68cb6e76bd4c40f37dd16cde8a8b5b44164f3eef08916c9df"
GPU = "final_test/predictions_test.csv.gz"
CURVE = "recheck/may2024_aligned_curves.csv"
SEEDS = ("42", "123", "456")
STATIC = {"codes", "mlat", "mlon", "lat", "lon"}
TOL = 0.001
H = np.timedelta64(1, "h")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs_ok():
    assert sha(ZIP) == ZIP_SHA and sha(DATA) == DATA_SHA


def prepare(w):
    inputs_ok()
    assert not any(w.iterdir())
    print(platform.python_version(), *(k+"="+version(k) for k in ("torch","numpy","pandas")))
    lib = next(Path(sys.prefix).glob("lib/python*/site-packages/torch/lib/libomp.dylib"))
    assert ctypes.CDLL(str(lib)).omp_get_thread_limit() == 1
    print("OpenMP thread limit verified at 1")
    model = w / "study/model"
    prefix = "evidence/model/"
    with zipfile.ZipFile(ZIP) as z:
        manifest = json.loads(z.read(prefix + "checksums.json"))
        for name, meta in manifest.items():
            if not (name.startswith("code/") or name in ("offline_dst.zip", GPU, CURVE, "README.md")):
                continue
            buf = z.read(prefix + name)
            assert len(buf) == meta["bytes"] and hashlib.sha256(buf).hexdigest() == meta["sha256"]
            if name == "README.md":
                assert b'scripts/offline_dst.py "$D" "$R/weights" --end-label 2024-05-10T23' in buf
                continue
            dest = model / name[5:] if name.startswith("code/") else w / prefix / name
            assert dest.resolve().is_relative_to(w)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(buf)
    (model / ".venv").symlink_to(Path(sys.prefix), target_is_directory=True)
    src = w / "study/data"
    src.mkdir()
    (src / "hourly_qc.npz").symlink_to(DATA)
    with np.load(DATA, allow_pickle=False) as f:
        ts, dst = f["time"], f["dst"]
        assert ts.dtype == "datetime64[h]" and (np.diff(ts) == H).all()
        # Fixed quiet-hour rule on historical inputs only. No forecast-dependent selection.
        quiet = next(i for i,t in enumerate(ts) if str(t).startswith("2023-06-")
                     and str(t).endswith("T11") and np.max(abs(dst[i-11:i+1])) <= 20)
        labels = ["2023-01-03T11", str(ts[quiet]), "2024-05-10T17", "2024-05-10T23", "2024-12-31T20"]
        cuts = {t: {} for t in labels}
        for key in f.files:
            arr = f[key]
            if key not in STATIC:
                assert len(arr) == len(ts)
            for t in labels:
                i = np.searchsorted(ts, np.datetime64(t))
                assert i >= 59 and ts[i] == np.datetime64(t)
                cuts[t][key] = arr if key in STATIC else arr[i-59:i+1].copy()
            del arr
    for t, fields in cuts.items():
        path = src / (t + ".npz")
        np.savez(path, **fields)
        with np.load(path, allow_pickle=False) as z:
            assert set(z.files) == set(fields)
            for k, v in fields.items():
                np.testing.assert_array_equal(z[k], v)
                if k not in STATIC:
                    assert len(z[k]) == 60
            assert z["time"][-1] == np.datetime64(t) and (np.diff(z["time"]) == H).all()
    short = cuts["2024-05-10T23"]
    np.savez(src / "short.npz", **{k: v if k in STATIC else v[1:] for k,v in short.items()})
    (w / "labels").write_text(" ".join(labels)+"\n")
    print("Input labels UTC", *labels, flush=True)


def verify(w):
    inputs_ok()
    short_error = (w / "short.err").read_text()
    assert 'assert len(raw["time"]) >= 60' in short_error and "AssertionError" in short_error
    labels = (w / "labels").read_text().split()
    with (w / "evidence/model" / CURVE).open(encoding="utf-8") as f:
        may = {r["valid_end_utc"]: r for r in csv.DictReader(f)}
    ref = {t: {} for t in labels}
    with gzip.open(w / "evidence/model" / GPU, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] != "gnn_dynamic_obs":
                continue
            t = r["time_utc"][:13]
            if t in ref:
                assert r["time_utc"] == t+":00:00Z" and r["seed"] not in ref[t]
                ref[t][r["seed"]] = [float(r["pred_h"+h]) for h in "123"]
    rows = []
    for t in labels:
        end = np.datetime64(t)
        files = [w/(t+"."+name) for name in ("full", "cut", "auto")]
        assert files[0].read_bytes() == files[1].read_bytes() == files[2].read_bytes(), t
        out, cut, auto = [json.loads(p.read_text()) for p in files]
        assert out["issue_end_utc"] == str(end+H)+"Z"
        assert out["valid_end_utc"] == [str(end+h*H)+"Z" for h in (2,3,4)]
        assert set(ref[t]) == set(out["per_seed_nT"]) == set(SEEDS)
        with np.load(w/"study/data"/(t+".npz"), allow_pickle=False) as z:
            b = z["B"][-13:]
            horizontal = np.sqrt(b[:,:,0]**2 + b[:,:,1]**2)
            valid = (np.isfinite(np.diff(horizontal,axis=0)).sum(0) >= 10).sum()
            assert valid == out["valid_stations"]
        cpu = np.array([out["per_seed_nT"][s] for s in SEEDS], dtype=float)
        gpu = np.array([ref[t][s] for s in SEEDS], dtype=float)
        cli = np.asarray(out["ensemble_nT"])
        np.testing.assert_array_equal(cpu.astype("f4").mean(0), cli)
        assert np.isfinite(cpu).all() and np.isfinite(gpu).all()
        diffs = abs(cpu-gpu)
        means = gpu.mean(0)
        for other in (cut,auto):
            np.testing.assert_array_equal(cpu,[other["per_seed_nT"][s] for s in SEEDS])
            np.testing.assert_array_equal(cli,other["ensemble_nT"])
        for j in range(3):
            valid_end = str(end+(j+2)*H)+":00:00Z"
            curve = ""
            if t.startswith("2024-05"):
                target = may[valid_end]
                assert target[f"issue_end_h{j+1}_utc"] == str(end+H)+":00:00Z"
                curve = float(target[f"gnn_dynamic_obs_h{j+1}_nT"])
                assert abs(curve-means[j]) < 1.e-6
            seed_flips = sum(int(((cpu[:,j]<=th)!=(gpu[:,j]<=th)).sum()) for th in (-50,-100))
            mean_flips = sum(int((cli[j]<=th)!=(means[j]<=th)) for th in (-50,-100))
            row = dict(input_label_utc=t+"Z",issue_end_utc=out["issue_end_utc"],
                       history_first_label_utc=str(end-59*H)+"Z",history_hours=60,
                       valid_stations=int(valid),h=j+1,valid_end_utc=out["valid_end_utc"][j],
                       cpu_full_nT=cli[j],cpu_cut_nT=cut["ensemble_nT"][j],
                       cpu_auto_nT=auto["ensemble_nT"][j],gpu_mean_nT=gpu[:,j].mean(),
                       cli_minus_gpu_nT=cli[j]-gpu[:,j].mean(),
                       cpu64_minus_gpu_nT=cpu[:,j].mean()-gpu[:,j].mean(),
                       max_abs_seed_diff_nT=diffs[:,j].max(),
                       full_cut_auto_json_identical=1,
                       seed_over_0p001=int((diffs[:,j]>TOL).sum()),
                       mean_over_0p001=int(abs(cli[j]-means[j])>TOL),
                       seed_threshold_flips=seed_flips,mean_threshold_flips=mean_flips,
                       may_curve_nT=curve)
            for i,s in enumerate(SEEDS):
                row["cpu_"+s+"_nT"],row["gpu_"+s+"_nT"] = cpu[i,j],gpu[i,j]
            rows.append(row)
    with (BASE / "check.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("PASS same CPU",len(rows),"ensemble cells. 59 h rejected. 60 h explicit/automatic and full JSON identical.")
    for col in ("cli_minus_gpu_nT","cpu64_minus_gpu_nT","max_abs_seed_diff_nT"):
        print(col,"max abs",max(abs(r[col]) for r in rows))
    for col in ("seed_over_0p001","mean_over_0p001","seed_threshold_flips","mean_threshold_flips"):
        print("CPU vs GPU",col,sum(r[col] for r in rows))


if __name__ == "__main__":
    work = Path(sys.argv[2]).resolve()
    assert work.parent == BASE and work.name.startswith(".replay.")
    {"prepare":prepare,"verify":verify}[sys.argv[1]](work)
