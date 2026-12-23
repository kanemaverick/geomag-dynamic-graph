"""Materialize all seven historical validation source trees without training or changing the worktree."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

root=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("loop",type=Path)
    ap.add_argument("dest",type=Path)
    a=ap.parse_args()
    archive=a.loop/"patches"
    rows=list(csv.DictReader((a.loop/"results.tsv").read_text().splitlines()[1:],delimiter="\t"))
    assert len(rows)==7
    a.dest.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=a.dest) as tmp:
        work=Path(tmp)
        shutil.copytree(root/"src",work/"src",ignore=shutil.ignore_patterns("__pycache__"))
        (work/"scripts").mkdir()
        for fn in ("run_guard.py","run_verify.py"):
            shutil.copy(root/"scripts"/fn,work/"scripts"/fn)
        shutil.copy(next(archive.glob("iter0*.py")),work/"src/config.py")
        def apply(p):
            subprocess.run(["patch","-s","-p1","-f"],input=p.read_bytes(),check=True,cwd=work)
        for i,row in enumerate(rows):
            if i:
                patch,=archive.glob("iter"+str(i)+"_"+row["status"]+"*.patch")
                assert patch.read_text().startswith("commit "+row["commit"])
                apply(patch)
            dest=a.dest/f"iter{i}"
            shutil.copytree(work,dest)
            def sha(f):
                return hashlib.sha256(f.read_bytes()).hexdigest()
            print(i,row["commit"],row["status"],row["metric"],sha(dest/"src/config.py"),sha(dest/"src/models.py"))
            if row["status"]=="discard":
                rev,=archive.glob(f"iter{i}_revert*.patch")
                apply(rev)
        for p in (work/"src").glob("*.py"):
            assert p.read_bytes()==(root/"src"/p.name).read_bytes()
    print("All patches and four reverts applied. Final src matches frozen tree.")


if __name__=="__main__":
    main()
