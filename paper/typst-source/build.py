#!/usr/bin/env python3
"""Offline reconstruction. Run from any location, using Python 3.10+ and Typst."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
FIGURES = ('map', 'network', 'jumpfig', 'architecture', 'contrast', 'leadfig', 'storm', 'snapshots', 'hindcast', 'attentionfig', 'basmap', 'polarfig', 'statefig', 'substorm', 'polar5fig', 'replayfig', 'pulsefig', 'shortfig', 'extfig', 'latencyfig', 'historyfig', 'availability', 'signfig', 'rankfig', 'windowfig', 'phasefig', 'riskfig', 'opfig', 'briefcase')
DOCS = ('paper','supplement','brief','oral')


def verify():
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        key, name = line.split('  ',1)
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest()!=key:
            raise ValueError('Checksum mismatch: '+name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--author',default='',help='Optional author as plain text')
    p.add_argument('--out',type=Path,default=ROOT/'output',help='New directory, default output beside build.py')
    p.add_argument('--verify',action='store_true',help='Check the unmodified archive before building')
    opt=p.parse_args()
    if opt.verify:
        verify()
    if not shutil.which('typst'):
        raise SystemExit('Typst 0.15+ is required on PATH.')
    out=opt.out.resolve()
    if out.exists() or out.is_relative_to(ROOT/'review'):
        raise SystemExit('Choose a new output folder outside review.')
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as cache:
        cache=Path(cache)
        work=cache/'work'
        # No copy of the supplied figure PDFs is used in the rebuild.
        shutil.copytree(ROOT/'review',work,ignore=shutil.ignore_patterns('*.pdf'))
        results=cache/'ready'
        (results/'figures').mkdir(parents=True)
        used=set()
        for stem in (*FIGURES,*DOCS):
            src=stem+'.typ'
            dest=(work if stem in FIGURES else results)/(stem+'.pdf')
            trace=cache/'deps.json'
            subprocess.run(['typst','compile','-j','2','--creation-timestamp','0',
                            '--input','author='+opt.author,'--deps',str(trace),src,str(dest)],
                           cwd=work,check=True)
            for dep in json.loads(trace.read_text(encoding='utf-8'))['inputs']:
                path=(work/dep).resolve()
                used.add(path.relative_to(work).as_posix())
            if stem in FIGURES:
                shutil.copyfile(dest,results/'figures'/dest.name)
        unused={f.relative_to(work).as_posix() for f in work.rglob('*.typ')}-used
        missing={stem+'.pdf' for stem in FIGURES}-used
        if unused or missing:
            raise ValueError('Unreferenced source / figure: '+str(sorted(unused|missing)))
        results.rename(out)
    print(f'Built {len(FIGURES)} figures and {len(DOCS)} documents in {out}')


if __name__=='__main__':
    main()
