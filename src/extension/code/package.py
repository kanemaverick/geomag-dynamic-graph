"""Copy an allowlist of extension results and inference code, with no raw input series."""
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import zipfile

from score import sha

root=Path("../../evidence/extension")
raw=Path("work/received")
outputs=Path("outputs")


def git(*args):
    return subprocess.check_output(["git",*args],text=True)


def cp(f,d):
    d.parent.mkdir(exist_ok=True,parents=True)
    copyfile(f,d)


def main():
    for p in [Path("README.md"),Path("RESULTS.md"),Path("additional-plan.md")]:
        cp(p,root/p)
    for f in [*Path(".").glob("*.py"),*Path("src").glob("*.py"),
              Path("requirements-cuda.txt"),Path("uv.lock"),Path("pyproject.toml")]:
        cp(f,root/"code"/f)
    for sub in ["tables","logs","figures"]:
        for p in (outputs/sub).iterdir():
            assert p.suffix in (".log",".csv",".gz",".png",".pdf",".json",".txt")
            cp(p,root/sub/p.name)
    for p in [raw/"training.log",raw/"config.json",raw/"extension_weights.zip",
              *sorted((raw/"inference").glob("*.npz")),raw/"inference/manifest.json",*sorted((raw/"run_records").glob("*.json"))]:
        cp(p,root/"results"/p.relative_to(raw))
    (root/"logs"/"git_log.txt").write_text(git("log","--format=%H %aI %s"))
    (root/"logs"/"model_changes.patch").write_text(git("diff","91bffb3","--","src"))
    meta={"delivery":git("rev-parse","HEAD").strip(),"frozen_training_version":git("rev-parse","4ed12dc").strip(),
          "frozen_baseline":"0f27041abf483b8c10539a7a6aad69876b90eab4",
          "primary_manifest":sha(Path("../../evidence/model/checksums.json")),
          "plan_sha256":sha(Path("additional-plan.md")),"local_qc":sha(Path("../data/hourly_qc.npz")),
          "local_ext":sha(Path("../extdata/hourly_2025.npz")),
          "input_predictions":sha(Path("../../evidence/model/final_test/predictions_test.csv.gz")),
          "received_zip":sha(Path("work/results.zip"))}
    assert git("diff","4ed12dc","--","src","experiment.py","offline_dst.py")==""
    assert meta["primary_manifest"]=="a4e1481e5909fb974708e9321781936c7675250a2f9d5ed716d07bc09defc1ba"
    (root/"logs"/"provenance.json").write_text(json.dumps(meta,indent=2)+"\n")
    manifest={}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name!="checksums.json":
            key=p.relative_to(root).as_posix()
            assert not any(s.startswith(".") for s in p.relative_to(root).parts)
            assert p.suffix not in (".pt",".pkl",".pth",".pyc",".npy")
            if p.suffix==".npz":
                assert p.parent.name=="inference" and p.stem in ["full_2324","masked_2324","year_2025"]
            if p.suffix in (".csv",".log",".txt",".json",".md",".py",".toml",".lock",".patch"):
                assert all(s not in p.read_text() for s in ["/"+"Users/",":/"+"Users/",":\\"+"Users\\"]),key
            manifest[key]={"bytes":p.stat().st_size,"sha256":sha(p)}
    (root/"checksums.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(len(manifest),"files",sum(r["bytes"] for r in manifest.values()),"bytes")
    print("SHA256",sha(root/"checksums.json"))
    assert all(sha(root/k)==v["sha256"] for k,v in manifest.items())


if __name__=="__main__":
    main()
