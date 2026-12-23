"""Render the evaluated Typst math tree to editable Office Math objects."""
import re
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def elem(tag, parent=None, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn(k.replace('_', ':')), str(v))
    if parent is not None:
        parent.append(e)
    return e


def visible(node):
    """Read typographic tokens independently, in subscript then superscript order."""
    if isinstance(node, (str, int, float)):
        return str(node)
    f = node['func']
    if f in ('sequence', 'table'):
        return ''.join(visible(n) for n in node['children'])
    if f in ('text', 'symbol', 'op'):
        return visible(node['text'])
    if f in ('space', 'h', 'linebreak', 'parbreak'):
        return ' '
    if f in ('v', 'hline', 'pagebreak'):
        return ''
    if f == 'styled':
        return visible(node['child'])
    if f == 'metadata':
        v = node['value']
        if v['t'] == 'cite':
            return '[' + str(v['s']) + ']'
        raise ValueError(v)
    if f == 'attach':
        return ''.join(visible(node[k]) for k in ['base','b','t'] if k in node)
    if f == 'frac':
        return visible(node['num']) + visible(node['denom'])
    if f == 'root':
        return '√' + visible(node.get('index','')) + visible(node['radicand'])
    if f == 'accent':
        return visible(node['base']) + node['accent']
    if f == 'overline':
        return visible(node['body']) + '\u0305'
    if f == 'footnote':
        return ''
    return visible(node['body'])


def tokenize_math(e):
    """Visible tokens from the saved OMML, including non-text delimiters."""
    name = e.tag.split('}')[-1]
    if name == 't':
        return e.text or ''
    def attr(path):
        return e.find(qn('m:' + name + 'Pr')).find(qn('m:' + path)).get(qn('m:val'))
    tokens = ''.join(tokenize_math(child) for child in e)
    if name == 'd':
        return attr('begChr') + tokens + attr('endChr')
    if name == 'nary':
        return attr('chr') + tokens
    if name == 'acc':
        return tokens + attr('chr')
    if name == 'bar':
        return tokens + '\u0305'
    if name == 'rad':
        return '√' + tokens
    return tokens


class Formula:
    def __init__(self, size):
        self.size = round(size * 2)

    def run(self, parent, text, upright=False):
        r = elem('m:r', parent)
        rp = elem('m:rPr', r)
        if upright and re.search(r'[a-zA-Z]', text):
            elem('m:nor', rp)
        else:
            elem('m:sty', rp, m_val='p' if upright else 'i')
        cfg = elem('w:rPr', r)
        elem('w:rFonts', cfg, w_ascii='STIX Two Math', w_hAnsi='STIX Two Math',
             w_eastAsia='Songti SC')
        elem('w:color', cfg, w_val='162C3B')
        elem('w:sz', cfg, w_val=self.size)
        t = elem('m:t', r)
        if text != text.strip():
            t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        t.text = text

    def build(self, p, node):
        parent = p._p
        if node['block']:
            parent = elem('m:oMathPara', parent)
            elem('m:jc', elem('m:oMathParaPr', parent), m_val='center')
        math = elem('m:oMath', parent)
        self.put(math, node['body'])

    def put(self, parent, n):
        f = n['func']
        if f == 'sequence':
            items = [v for v in n['children'] if v['func'] != 'space']
            i = 0
            while i < len(items):
                child = items[i]
                if child['func'] == 'attach' and child['base'].get('text') == '∑':
                    # Bind a following factor to avoid an empty editable sum box.
                    s = elem('m:nary', parent)
                    pr = elem('m:naryPr', s)
                    elem('m:chr', pr, m_val='∑')
                    elem('m:limLoc', pr, m_val='undOvr')
                    elem('m:grow', pr, m_val=1)
                    for k, tag in [('b','sub'), ('t','sup')]:
                        if k not in child:
                            elem('m:'+tag+'Hide', pr, m_val=1)
                        b = elem('m:'+tag, s)
                        if k in child:
                            self.put(b, child[k])
                    i += 1
                    self.put(elem('m:e', s), items[i])
                else:
                    self.put(parent, child)
                i += 1
        elif f in ('text', 'symbol'):
            text = n['text']
            self.run(parent, text, f == 'text' or not re.match(r'[a-zA-Zα-ω]', text))
        elif f == 'op':
            self.run(parent, '\u2009'+visible(n)+'\u2009', True)
        elif f == 'h':
            self.run(parent, '\u2003', True)
        elif f == 'attach':
            assert set(n) <= {'func','base','t','b'}, n
            tag = 'sSubSup' if 'b' in n and 't' in n else 'sSub' if 'b' in n else 'sSup'
            s = elem('m:'+tag, parent)
            for k, e in [('base','e'),('b','sub'),('t','sup')]:
                if k in n:
                    self.put(elem('m:'+e, s), n[k])
        elif f == 'lr':
            children = n['body']['children']
            d = elem('m:d', parent)
            props = elem('m:dPr', d)
            elem('m:begChr', props, m_val=children[0]['text'])
            elem('m:endChr', props, m_val=children[-1]['text'])
            grow = any(k in str(children) for k in ("'frac'", "'root'", "'overline'", "'acc'"))
            elem('m:grow', props, m_val=int(grow))
            self.put(elem('m:e', d), dict(func='sequence', children=children[1:-1]))
        elif f == 'frac':
            s = elem('m:f', parent)
            self.put(elem('m:num', s), n['num'])
            self.put(elem('m:den', s), n['denom'])
        elif f == 'root':
            s = elem('m:rad', parent)
            elem('m:degHide', elem('m:radPr', s), m_val=int('index' not in n))
            degree = elem('m:deg', s)
            if 'index' in n:
                self.put(degree, n['index'])
            self.put(elem('m:e', s), n['radicand'])
        elif f == 'overline':
            s = elem('m:bar', parent)
            elem('m:pos', elem('m:barPr', s), m_val='top')
            self.put(elem('m:e', s), n['body'])
        elif f == 'accent':
            s = elem('m:acc', parent)
            elem('m:chr', elem('m:accPr', s), m_val=n['accent'])
            self.put(elem('m:e', s), n['base'])
        else:
            raise ValueError(f'Unsupported math node: {n}')
