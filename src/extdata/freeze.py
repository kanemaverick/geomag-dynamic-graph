"""Optional reconstruction of reference.json from the frozen original data module.
Reads only static station fields from hourly_qc.npz and the TRAIN B slice from hourly.npz.
"""
import argparse
import json
from pathlib import Path
import tempfile
import zipfile
import numpy as np
import sys

ORIGINAL = {
    "download_omni.py": "f2ce43e6d0d5d7d10f0d15243c78e65327ac534938ade0e56704491891affdc6",
    "build_hourly.py": "2d4f2111a8953a25fc297e4c7f916212c212b4659d0b38ec22738b89e123ee14",
    "build_hourly_qc.py": "5b52a949200df1df2428503f1ba482f97a4e75d79759391dc2f32d809644473d",
}
SELECTED = "bb20c90773ff28620a7c83e1f153946fba38860619049b1f1c8e014a2ce6f8be"
BASE = "448a6209b5d61e772548abbdf796d4522139c316475aeb483bcefb800f8efd6c"
QC = "38f557e8b96798c68cb6e76bd4c40f37dd16cde8a8b5b44164f3eef08916c9df"
TRAIN = 87672
STATIC = ("codes", "lat", "lon", "mlat", "mlon")
KEYS = ("time", *STATIC, "B", "dst", "bz", "speed", "density", "pressure")


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def modules(directory):
    import hashlib
    for name, expected in ORIGINAL.items():
        require(hashlib.sha256((directory / "scripts" / name).read_bytes()).hexdigest() == expected, name)
    sys.path.insert(0, str(directory.resolve() / "scripts"))
    import build_hourly, build_hourly_qc, download_omni
    return build_hourly, build_hourly_qc, download_omni


def refs(directory, destination):
    wdc, qc, _ = modules(directory)
    for name, expected in [("selected_stations.json", SELECTED), ("hourly.npz", BASE), ("hourly_qc.npz", QC)]:
        require(wdc.sha256_file(directory/name) == expected, name)
    sel = json.loads((directory/"selected_stations.json").read_text())
    with np.load(directory/"hourly_qc.npz", allow_pickle=False) as f:
        require(tuple(f.files) == KEYS, "keys")
        ref = {k: f[k].tolist() for k in STATIC}
    require(ref["codes"] == sel["codes"] == [s["code"] for s in sel["stations"]], "codes")
    for k in STATIC[1:]:
        require(ref[k] == [s[k] for s in sel["stations"]], k)
    ref.update(source_sha256={"hourly.npz": BASE, "hourly_qc.npz": QC, "selected_stations.json": SELECTED,
                              **ORIGINAL}, train_hours=TRAIN, train_reference={})
    with np.load(directory/"hourly.npz", allow_pickle=False) as f:
        require(np.array_equal(f["time"][:TRAIN], np.arange("2012-01-01", "2022-01-01", dtype="datetime64[h]")), "train")
        for k in STATIC:
            require(f[k].tolist() == ref[k], "static mismatch")
    # Transpose small blocks into temporary per-station streams for bounded memory.
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        paths = [Path(tmp)/s for s in ref["codes"]]
        with zipfile.ZipFile(directory/"hourly.npz") as z, z.open("B.npy") as stream:
            require(np.lib.format.read_magic(stream) == (1, 0), "npy")
            shape, f_order, dtype = np.lib.format.read_array_header_1_0(stream)
            require(shape == (113976, 68, 3) and not f_order and dtype == np.dtype("<f8"), "layout")
            for i in range(0, TRAIN, 2048):
                n = min(TRAIN - i, 2048)
                b = np.frombuffer(stream.read(n*68*3*8), dtype=dtype).reshape(n, 68, 3)
                for j, p in enumerate(paths):
                    with p.open("ab") as out:
                        out.write(b[:, j, :].tobytes())
        for code, p in zip(ref["codes"], paths):
            b = np.fromfile(p, dtype="<f8").reshape(TRAIN, 3)
            f = np.sqrt(np.sum(b**2, axis=1))
            keep = np.isfinite(b).all(axis=1) & (f >= qc.F_MIN_NT) & (f <= qc.F_MAX_NT)
            require(keep.any(), code)
            ref["train_reference"][code] = dict(qc1_valid=int(keep.sum()),
                xyz_nT=np.median(b[keep], axis=0).tolist(), f_nT=float(np.median(f[keep])))
    mos = ref["train_reference"]["MOS"]
    require(mos["xyz_nT"] == [16738.2, 3219.6, 49854.9] and round(mos["f_nT"], 2) == 52689.41, "MOS")
    with destination.open("x") as f:
        f.write(json.dumps(ref, indent=2) + "\n")
    print("Frozen", len(ref["codes"]), "MOS", mos, wdc.sha256_file(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    refs(args.data, args.out)
