"""Evaluate only paper.typ and recursively referenced sources in a private copy."""
import hashlib
import json
import re
import os
import subprocess
import tempfile
from pathlib import Path

from omml import visible

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = Path(os.getenv('GEOMAG_REVIEW',ROOT/'review')).expanduser().resolve()
DEST = Path(os.getenv('GEOMAG_WORD',ROOT/'word')).expanduser().resolve()
CHECK = HERE / '.check'
RUNTIME = Path(os.getenv('CODEX_DEPENDENCIES',
              Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies')).resolve()
SKILL = Path(os.getenv('DOCUMENTS_SKILL',Path.home() /
             '.codex/plugins/cache/openai-primary-runtime/documents/26.1221.11919/skills/documents')).resolve()
AUTHOR = '作者：____________'
FILES = {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(src, dest):
    src = src.resolve()
    key = src.relative_to(SRC).as_posix()
    data = src.read_bytes()
    FILES[key] = hashlib.sha256(data).hexdigest()
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_bytes(data)


def shadow(tmp):
    """Use a real compiler dependency trace. File paths can be computed at run time."""
    deps = tmp/'trace.json'
    subprocess.run(['typst','compile','-j','2','--deps',str(deps),'--input','author=',
                    'paper.typ',str(tmp/'proof.pdf')],cwd=SRC,check=True)
    for name in json.loads(deps.read_text())['inputs']:
        path = (SRC/name).resolve()
        key = path.relative_to(SRC)
        if key.name in ('supplement.typ','brief.typ','oral.typ') or key.name.startswith('s-'):
            raise ValueError('Main paper only: '+key.as_posix())
        if path.suffix == '.pdf':
            FILES[key.as_posix()] = digest(path)
            continue
        copy = tmp/key
        capture(path,copy)
        if path.suffix == '.typ':
            content = copy.read_text()
            # The serialized styled node omits Typst's double-struck variant.
            if 'bb(E)' in content or 'bb(1)' in content:
                copy.write_text(content.replace('bb(E)','𝔼').replace('bb(1)','𝟙'))


def get_paper(author=AUTHOR):
    FILES.clear()
    CHECK.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CHECK) as tmp:
        tmp = Path(tmp)
        shadow(tmp)
        design = tmp / 'design.typ'
        design.write_text(design.read_text()+'\n'+(HERE/'metadata.typ').read_text())
        result = subprocess.check_output(['typst','eval','query(<article>).first().value',
                                          '--in','paper.typ','--input','author='+author],cwd=tmp)
    (CHECK/'article.json').write_bytes(result)
    return json.loads(result)


def flatten(n):
    if n['func'] == 'sequence':
        for child in n['children']:
            yield from flatten(child)
    elif n['func'] == 'styled':
        yield from flatten(n['child'])
    else:
        yield n


def blocks(content, default='text'):
    """Keep explicit Typst page boundaries. Separate display equations from paragraphs."""
    tokens = []
    def flush():
        while tokens and tokens[-1]['func']=='space':
            tokens.pop()
        if tokens:
            yield dict(t=default, body=dict(func='sequence', children=list(tokens)))
            tokens.clear()
    for n in flatten(content):
        f = n['func']
        if f == 'space' and not tokens:
            continue
        if f == 'metadata' and n['value']['t'] != 'cite':
            yield from flush()
            yield n['value']
        elif f in ('parbreak','v','pagebreak','table','block','align'):
            yield from flush()
            if f == 'table':
                yield dict(t=f, body=n)
            elif f == 'pagebreak':
                yield dict(t=f)
            elif f in ('block','align'):
                yield from blocks(n['body'],f)
        elif f == 'equation' and n['block']:
            yield from flush()
            yield dict(t='formula',body=n)
        elif f in ('text','space','equation','metadata','footnote','link','emph','strong',
                   'linebreak','super','sub','symbol','h'):
            tokens.append(n)
        else:
            raise ValueError(f'Unsupported paragraph element: {n}')
    yield from flush()


def rows(table):
    """Resolve native rowspans/colspans and the positions of horizontal rules."""
    cols = len(table['columns'])
    filled, rules, cells = set(), [], []
    y = x = 0
    for node in table['children']:
        while (y,x) in filled:
            x += 1
            if x == cols:
                y += 1
                x = 0
        if node['func']=='hline':
            # A full rule may cross a vertical merge in the previous row.
            rules.append((node.get('y',y), node.get('start',0), node.get('end',cols)))
            continue
        assert node['func']=='cell' and 'x' not in node and 'y' not in node, node
        h, w = node.get('rowspan',1), node.get('colspan',1)
        assert x+w <= cols
        for i in range(y,y+h):
            for j in range(x,x+w):
                assert (i,j) not in filled
                filled.add((i,j))
        cells.append((y,x,h,w,node))
    assert len(filled)%cols == 0
    height = len(filled)//cols
    headers = next((r for r,start,end in rules if 0<r<height and start==0 and end==cols),1)
    headers = max(headers, max(a for i,j,a,b,n in cells if i==0))
    return height,headers,rules,cells


def expected(b):
    """Independently form the visible text stream expected from each semantic block."""
    f = b['t']
    if f == 'titleblock':
        return [visible(b['title']),visible(b['subtitle'])]
    if f == 'titleline':
        return [str(b['n'])+visible(b['name'])]
    if f == 'sub':
        return [visible(b['name'])]
    if f == 'tabtitle':
        return ['表'+str(b['n'])+visible(b['head'])]
    if f == 'cap':
        return [b['k']+str(b['n'])+visible(b['head'])+visible(b['note'])]
    if f == 'refrow':
        return ['['+str(b['n'])+']'+visible(b['body'])]
    if f == 'table':
        return [visible(x) for x in b['body']['children'] if x['func']=='cell']
    if f in ('pagebreak','im'):
        return []
    return [visible(b['body'])]


def walk(node):
    if isinstance(node,dict):
        yield node
        for v in node.values():
            yield from walk(v)
    if isinstance(node,list):
        for v in node:
            yield from walk(v)



# Numbers are those of the current article. Do not link S-series supplement citations.
CROSSREF = re.compile(
    r'(?<!动)(?<!静)(?<!位)(?<!换)(?<!理)(?<!态)(?<!号)(?<!值)([图表]) +([0-9]+[a-z]?)(?![a-z0-9])'
    r'|第 +([0-9]+(?:\.[0-9]+)*) +节'
    r'|(?<=文献 |档案 )\[([0-9]+)\]'
)


def crossref(m, names):
    kind,num,section,citation=m.groups()
    if section:
        return 'Section'+section.replace('.','_')
    if citation:
        return 'Source'+citation
    name = ('Figure' if kind=='图' else 'Table')+num
    return name if name in names else name.rstrip('abcdefghi')
