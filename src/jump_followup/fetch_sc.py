"""Collect the Ebre SC reference tables for retrospective checks only."""
from pathlib import Path
import sys
import hashlib
import csv
from urllib.request import Request, urlopen


def fetch(work):
    work.mkdir(parents=True, exist_ok=True)
    records = []
    for year in range(2015, 2026):
        label = 'd' if year <= 2022 else 'p'
        url = f'https://www.obsebre.es/php/geomagnetisme/vrapides/ssc_{year}_{label}.txt'
        path = work/f'sc{year}.txt'
        if not path.exists():
            req = Request(url, headers={'User-Agent': 'Mozilla/5.0 (geomag research)'})
            with urlopen(req, timeout=30) as r:
                data = r.read()
            assert str(year).encode() in data and b'<html' not in data.lower()
            path.write_bytes(data)
        records.append([year, url, hashlib.sha256(path.read_bytes()).hexdigest()])
        print(year, path.stat().st_size, flush=True)
    with (work/'sources.csv').open('w', newline='') as fp:
        csv.writer(fp, lineterminator='\n').writerows([['year', 'url', 'sha256'], *records])


if __name__ == '__main__':
    fetch(Path(sys.argv[1]))
