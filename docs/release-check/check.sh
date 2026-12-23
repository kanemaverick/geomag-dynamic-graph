#!/bin/sh
# Run from any directory using an existing CPU-only Python environment.
set -eu
umask 077
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CODEX_MEMORY_CLASS=heavy
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
CPU=${CPU_ENV:-../study/extension/.venv}
test -x "$CPU/bin/python"
W=$(mktemp -d "$PWD/.replay.XXXXXXXX")
trap 'rm -rf -- "$W"' EXIT
trap 'exit 1' INT TERM HUP
"$CPU/bin/python" check.py prepare "$W"
(
    cd "$W/study/model/exp_gnn_dst"
    PY=../.venv/bin/python
    E=../../../evidence/model
    D=../../data/hourly_qc.npz
    mkdir -p outputs/reproduction
    R=outputs/reproduction
    $PY -m zipfile -e "$E/offline_dst.zip" "$R/weights"
    for t in $(cat "$W/labels"); do
        $PY scripts/offline_dst.py "$D" "$R/weights" --end-label "$t" > "$W/$t.full"
    done
    # Remove only the temporary symlink. Each slice contains exactly 60 completed hours.
    test -L "$D"
    unlink "$D"
    for t in $(cat "$W/labels"); do
        D="../../data/$t.npz"
        $PY scripts/offline_dst.py "$D" "$R/weights" --end-label "$t" > "$W/$t.cut"
        $PY scripts/offline_dst.py "$D" "$R/weights" > "$W/$t.auto"
    done
    # A one-hour-short slice must be rejected by the documented minimum-history check.
    if $PY scripts/offline_dst.py ../../data/short.npz "$R/weights" > "$W/short.out" 2> "$W/short.err"; then
        echo 'Unexpected success on a 59-hour input' >&2
        exit 1
    fi
)
"$CPU/bin/python" check.py verify "$W"
