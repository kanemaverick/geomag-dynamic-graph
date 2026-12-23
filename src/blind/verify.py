"""Read-only SHA-256, arithmetic, epoch, hourly, paired-CI and event checks."""
import os
for variable in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[variable]="2"

from pathlib import Path
import json
from score import run,sha
from selftest import main


def verify():
    files=json.loads(Path("checksums.json").read_text(encoding="utf-8"))
    for p,h in files.items():
        assert sha(p)==h,p
    print("SHA-256 OK",len(files))
    main()
    run(Path("outputs"),Path("tables"),True)


if __name__=="__main__":
    verify()
