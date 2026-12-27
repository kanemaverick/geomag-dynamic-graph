"""Fetch catalog data privately. UTC times are used only for stratification."""
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.request import urlopen

from drivers import classify

RC = 'https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm'
NASA = 'https://ccmc.gsfc.nasa.gov/DONKI/WS/get/HSS'
EBRE = 'https://www.obsebre.es/php/geomagnetisme/vrapides/'
DAY = dt.timedelta(days=1)


def sources():
    yield 'rich', RC
    start = dt.date(2022, 12, 28)
    while start.year < 2026:
        end = min(dt.date(2025, 12, 31), start+59*DAY)
        yield f'hss_{start}.json', f'{NASA}?startDate={start}&endDate={end}'
        start = end+DAY
    for year in (2023, 2024, 2025):
        for kind in ('ssc', 'sfe'):
            status = 'd' if kind == 'sfe' and year == 2023 else 'p'
            yield f'{kind}{year}', f'{EBRE}{kind}_{year}_{status}.txt'


def fetch(folder):
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    for name, url in sources():
        path = folder/name
        if not path.exists():
            with urlopen(url, timeout=40) as res:
                raw = res.read()
            if name.startswith('hss'):
                raw = raw.strip() or b'[]'
                assert isinstance(json.loads(raw), list)
            path.write_bytes(raw)
        records.append([name, url, hashlib.sha256(path.read_bytes()).hexdigest()])
    with (folder/'sources.csv').open('w', newline='') as fp:
        csv.writer(fp, lineterminator='\n').writerows([['cache', 'url', 'sha256'], *records])


def rc_times(folder):
    text = (folder/'rich').read_text(encoding='latin-1')
    for row in re.split('<tr[^>]*>', text, flags=re.I):
        cells = [re.sub('<[^>]+>', '', c).strip()
                 for c in re.split('<td[^>]*>', row, flags=re.I)[1:4]]
        if len(cells) == 3 and re.search(r'202[2-5]/', cells[1]):
            a, b, c = (dt.datetime.strptime(v, '%Y/%m/%d %H%M') for v in cells)
            assert a <= b < c, cells
            yield a, b, c


def rapid(path, year):
    """Ebre lists use UTC date and minute. Keep all listed SFE qualifications."""
    for line in path.read_text(encoding='latin-1').splitlines()[10:]:
        if not line.strip():
            continue
        fields = line.replace(':', ' ').split()
        if fields[0].isalpha():
            month = dt.datetime.strptime(fields.pop(0), '%B').month
        if fields[0] != 'NONE':
            yield dt.datetime(year, month, *map(int, fields[:3]))


class Catalog:
    def __init__(self, folder, start):
        origin = dt.datetime(start, 1, 1)
        def hours(time):
            return (time-origin).total_seconds()/3600
        self.ic = []
        self.hss = []
        self.ssc = []
        self.sfe = []
        for a, b, c in rc_times(folder):
            if a < b:
                self.ic.append((hours(a), hours(b), 'sheath'))
            self.ic.append((hours(b), hours(c), 'ejecta'))
        for name, _ in sources():
            if name.startswith('hss'):
                for event in json.loads((folder/name).read_bytes()):
                    # Only use near-Earth detections. STEREO-only observations
                    # do not provide an arrival time at Earth's L1.
                    if not any(i['displayName'].startswith(('ACE:', 'DSCOVR:'))
                               for i in event['instruments']):
                        continue
                    time = dt.datetime.strptime(event['eventTime'], '%Y-%m-%dT%H:%MZ')
                    self.hss.append(hours(time))
        assert len(set(self.hss)) == len(self.hss)
        self.wide = self.ic + [(h-12, h+48, 'stream') for h in self.hss]
        self.short = self.ic + [(h, h+24, 'stream') for h in self.hss]
        for y in range(2023, 2026):
            for line in (folder/f'ssc{y}').read_text(encoding='latin-1').splitlines():
                if line.strip().endswith('SSC') and line.startswith(str(y)):
                    self.ssc.append(hours(dt.datetime(*map(int, line.split()[:5]))))
            self.sfe.extend(hours(x) for x in rapid(folder/f'sfe{y}', y))

    def classify(self, hour):
        ic = {k for a, b, k in self.ic if a < hour+1 and b > hour-5}
        hss = any(h < hour+1 and h+48 > hour-5 for h in self.hss)
        prior = any(h-12 < hour+1 and h > hour-5 for h in self.hss)
        return dict(driver=classify(hour, self.wide), narrow=classify(hour, self.short),
                    ic_part='+'.join(sorted(ic)) or 'none',
                    stream_part='hss' if hss else 'interface_candidate' if prior else 'none')


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    fetch(folder)
    c = Catalog(folder, 2023)
    print('RC incl. 2022, HSS, SSC, SFE', len(list(rc_times(folder))),
          len(c.hss), len(c.ssc), len(c.sfe))
