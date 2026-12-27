"""Run one finite batch from prior caches. No scheduler or network access."""
from pathlib import Path
import os
import sys
import subprocess


def run(qc, extra, cache, clock, batch, work):
    work.mkdir(parents=True, exist_ok=False)
    out = work/'tables'
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    for script, args in [('arrival_data', [qc, extra, clock, work]),
                         ('lock_arrival', [cache, clock, batch, work]),
                         ('replay_arrival', [cache, clock, batch, work, out]),
                         ('audit_arrival', [work, out]),
                         ('same_age', [cache, clock, batch, work, out]),
                         ('post_check', [out])]:
        path = Path(__file__).with_name(script+'.py')
        subprocess.run([sys.executable, '-B', str(path), *map(str, args)], check=True, env=env)
    print('Completed fixed-delay replays and cross-checks.')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
