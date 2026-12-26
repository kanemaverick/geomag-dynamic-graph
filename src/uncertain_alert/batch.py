"""Run one finite batch from prior caches. No scheduler or network access."""
from pathlib import Path
import os
import sys
import subprocess


def run(cache, source, work):
    work.mkdir(parents=True, exist_ok=False)
    out = work/'tables'
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    for script, args in [('fit_bands', [source, work]),
                         ('policy_bands', [cache, source, work]),
                         ('replay_bands', [cache, source, work, out]),
                         ('trace_losses', [cache, source, work, out]),
                         ('check_inputs', [cache, source, work, out])]:
        path = Path(__file__).with_name(script+'.py')
        subprocess.run([sys.executable, '-B', str(path), *map(str, args)], check=True, env=env)
    print('Completed uncertainty and timing replays and cross-checks.')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
