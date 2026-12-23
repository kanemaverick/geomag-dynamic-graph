#!/usr/bin/env python3
"""Run offline, sequentially, with no changes to the delivered evidence tree."""
import gc
import os
from pathlib import Path
import runpy
import sys

from packcheck import ADDED_CHECKS

ROOT=Path(__file__).resolve().parents[1]
MODULES="audit data physics model substorm risk short pulse extdata extension jumps lead basdata polar5 replication replay window aecheck polar phase".split()+list(ADDED_CHECKS)
STEPS=[
    "audit/check.py","audit/calendar_ci.py --verify audit/calendar_ci.csv","audit/probe.py",
    "audit/substorm_matmul.py","audit/s2.py","audit/rank.py","audit/increments.py",
    "jumps/code/run.py --verify","window/code/verify.py","lead/replay.py --verify","lead/test_replay.py",
    "phase/code/replay.py","audit/phase_check.py",
    "audit/s6c.py","aecheck/aecheck/verify_tables.py aecheck","audit/indices.py","audit/polar_check.py",
    "audit/extension_check.py","audit/sectors.py","audit/replay2005.py","audit/replay_products.py",
    "audit/abg.py",
    *(cmd for checks in ADDED_CHECKS.values() for cmd in checks),
]


def run(command):
    print("\n>>>",command,flush=True)
    oldargv,oldpath=sys.argv,sys.path[:]
    script,*args=command.split()
    file=ROOT/script
    sys.argv=[str(file)]+args
    sys.path.insert(0,str(file.parent))
    try:
        runpy.run_path(str(file),run_name="__main__")
    except SystemExit as e:
        if e.code not in (0,None):
            raise
    finally:
        sys.argv=oldargv
        sys.path[:]=oldpath
        gc.collect()


if __name__=="__main__":
    if len(sys.argv)!=1 or not __debug__:
        raise SystemExit("Use python -B audit/verify_all.py without optimization or arguments")
    sys.dont_write_bytecode=True
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    os.chdir(ROOT)
    for module in MODULES:
        if not (ROOT/module).is_dir():
            raise FileNotFoundError(module)
    if (ROOT/"SHA256SUMS").is_file() or (ROOT/"PACKAGE.md").is_file():
        run("audit/package.py --verify")
        run("audit/packcheck.py")
    else:
        print("Source tree without package index. Distribution checks skipped.")
    for cmd in STEPS:
        run(cmd)
    print("\nPASS",len(STEPS),"offline checks. No raw arrays, training or new inference.")
