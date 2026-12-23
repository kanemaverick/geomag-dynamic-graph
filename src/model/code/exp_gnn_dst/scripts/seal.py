"""Assemble the local evidence folder, preserving raw run outputs and scanning exported files."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs"
W=ROOT.parent/".work"
DEST=ROOT.parents[2]/"evidence"/"model"


def cp(f,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(f,p)


def dig(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)


def main():
    dst=DEST
    logs=OUT/"logs"
    a=json.loads((W/"remote.json").read_text())
    b=json.loads((W/"local.json").read_text())
    assert a["arrays"]==b["arrays"]
    assert {k for k in a["sources"] if a["sources"][k]!=b["sources"][k]}=={"scripts/export_evidence.py"}
    assert git("diff","frozen-design-v1","--","src","scripts/run_ablation.py")==b""
    ar=ROOT/"autoresearch"/"loop-261223-0054"
    replay={}
    for row in csv.DictReader((ar/"results.tsv").read_text().splitlines()[1:],delimiter="\t"):
        tag=row["commit"]
        tree=W/"validation"/("iter"+row["iteration"])
        for p in tree.rglob("*.py"):
            assert p.read_bytes()==git("show",tag+":"+p.relative_to(tree).as_posix())
        replay[tag]=git("rev-parse",tag).decode().strip()
    record={"file_array_hash_method":"C-order ndarray.tobytes(), SHA256. Values = dtype, shape, exact digest, optional NaN-replaced digest.",
            "remote_qc_file":json.loads((OUT/"final_test"/"metadata.json").read_text())["data_sha256"],
            "local_qc_file":dig(ROOT.parents[1]/"data"/"hourly_qc.npz"),
            "controls_file":dig(dst.parent/"physics"/"controls_dst50_nonoverlap.csv"),
            "snapshot_at_handoff":{"remote":a,"local":b},
            "all_12_arrays_identical":True,"replayed_sources_match_git":replay,
            "freeze":git("rev-parse","frozen-design-v1").decode().strip(),
            "delivery":git("rev-parse","HEAD").decode().strip(),
            "superseded_figures":{p.name:dig(p) for d in [OUT/"final_test"/"figures",OUT/"interpretation"]
                    for p in d.iterdir() if (OUT/"corrected"/p.name).exists()}}
    (logs/"provenance.json").write_text(json.dumps(record,indent=2)+"\n")
    with (OUT/"final_test"/"metrics_per_seed.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==27
    with (logs/"frozen_training.csv").open("w",newline="") as f:
        cols=list(rows[0])[:7]+["rmse_mean3"]
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for fn in ("last_verify.json","qc_verify.json"):
        cp(W/fn,logs/("iter6_verify.json" if fn.startswith("last") else fn))
    for directory in ("logs","recheck","interpretation","final_test"):
        for p in (OUT/directory).rglob("*"):
            if p.is_file():
                corrected=OUT/"corrected"/p.name
                cp(corrected if corrected.exists() else p,dst/p.relative_to(OUT))
    for p in (ROOT/"autoresearch").rglob("*"):
        if p.is_file():
            cp(p,dst/p.relative_to(ROOT))
    (dst/"autoresearch"/"git_log.txt").write_bytes(git("log","--stat","--decorate","-n","30"))
    for d in ["src","scripts","tests"]:
        for p in (ROOT/d).glob("*.py"):
            cp(p,dst/"code"/ROOT.name/p.relative_to(ROOT))
    for f in ("uv.lock","pyproject.toml","requirements-cuda.txt"):
        cp(ROOT.parent/f,dst/"code"/f)
    for name in ("README.md","RESULTS.md"):
        cp(ROOT.parent/name,dst/name)
    # Keep the historical text intact, preceded by the scope and errata.
    (dst/"METHODS_FROZEN.md").write_text((ROOT/"ERRATA.md").read_text()+"\n\n---\n\n"+(ROOT.parent/"METHODS_FROZEN.md").read_text())
    entries=["preprocessing.json","seed_42.npz","seed_123.npz","seed_456.npz","SHA256SUMS"]
    with zipfile.ZipFile(dst/"offline_dst.zip","w") as z:
        for name in entries:
            z.writestr(zipfile.ZipInfo(name),(OUT/"offline"/name).read_bytes())
    manifest={}
    for p in sorted(dst.rglob("*")):
        if not p.is_file() or p.name=="checksums.json":
            continue
        name=p.relative_to(dst).as_posix()
        assert not any(part.startswith(".") for part in p.relative_to(dst).parts)
        assert p.suffix not in [".pt",".npz",".pkl",".pyc",".pth"]
        if p.suffix in (".md",".txt",".log",".py",".tsv",".json",".csv",".patch",".lock"):
            assert not any(tok in p.read_text() for tok in ("/"+"Users/","C:"+"\\Users",":/"+"Users/")),name
        manifest[name]={"bytes":p.stat().st_size,"sha256":dig(p)}
    (dst/"checksums.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("FILES",len(manifest),"manifest SHA256",dig(dst/"checksums.json"))
    print("WEIGHTS ZIP", (dst/"offline_dst.zip").stat().st_size, dig(dst/"offline_dst.zip"))


if __name__=="__main__":
    main()
