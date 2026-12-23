"""Compare the saved DOCX with evaluated Typst, including tables and math."""
from io import BytesIO
import re
from zipfile import ZipFile

from lxml import etree as ET
from PIL import Image
from docx.oxml.ns import nsmap,qn
import pypdfium2 as pdf

from source import walk, expected, rows, digest, CROSSREF, crossref
from omml import tokenize_math,visible

NS = {k:nsmap[k] for k in ('w','m','wp','r','a')}


def xp(element,path):
    return element.xpath(path,namespaces=NS)


def clean(text):
    return re.sub(r'\s+','',text)


def docx_content(p):
    return ''.join(n.text or '' if n.tag==qn('w:t') else tokenize_math(n)
                   for n in xp(p,'.//w:t | .//m:oMath'))


def same(a,b,name):
    if a==b:
        return
    for i,(l,r) in enumerate(zip(a,b)):
        if l!=r:
            raise ValueError(f'{name} mismatch at {i}: {l!r} vs {r!r}')
    raise ValueError(f'{name} lengths: {len(a)} vs {len(b)}')


def check_docx(path,blocks):
    entries = list(walk(blocks))
    with ZipFile(path) as z:
        assert z.testzip() is None
        root = ET.fromstring(z.read('word/document.xml'))
        rels = {e.get('Id'):e.get('Target') for e in ET.fromstring(z.read('word/_rels/document.xml.rels'))}
        nodes = xp(root,'//w:body//w:p')
        target = [clean(t) for b in blocks for t in expected(b) if clean(t)]
        texts = [clean(docx_content(p)) for p in nodes]
        actual = [s for s in texts if s]
        same(target,actual,'paragraphs and cells')
        numbers = lambda text: re.findall(r'[+−-]?\d+(?:[.,]\d+)*%?',text)
        same(numbers(' '.join(target)),numbers(' '.join(actual)),'numbers')
        eqs = xp(root,'//m:oMath')
        same([clean(visible(n)) for n in entries if n.get('func')=='equation'],
             [clean(tokenize_math(e)) for e in eqs],'equations')
        for prefix in ('xi','UG'):
            # Check time arguments explicitly. Grouped subscripts silently change the meaning.
            eq = next((e for e in eqs if tokenize_math(e).startswith(prefix+'(t)=')),None)
            if eq is not None:
                assert [tokenize_math(e) for e in eq[:2]] == [prefix,'(t)'],prefix
        for f,tag in [('frac','f'),('root','rad'),('overline','bar'),('accent','acc'),('lr','d')]:
            assert sum(x.get('func')==f for x in entries)==len(xp(root,'//m:'+tag)), f
        tnodes = xp(root,'//w:tbl')
        src_tables = [b['body'] for b in blocks if b['t']=='table']
        same([rows(t)[0] for t in src_tables],[len(xp(t,'./w:tr')) for t in tnodes],'table rows')
        same([rows(t)[1] for t in src_tables],[len(xp(t,'.//w:tblHeader')) for t in tnodes],'headers')
        cells = 0
        for n,t in zip(src_tables,tnodes):
            src = [clean(visible(c)) for c in n['children'] if c['func']=='cell']
            dst = [clean(docx_content(c)) for c in xp(t,'./w:tr/w:tc')
                   if not xp(c,'./w:tcPr/w:vMerge[not(@w:val) or @w:val="continue"]')]
            same(src,dst,'table cells')
            for i,j,a,b,c in rows(n)[3]:
                xmlrow=xp(t,'./w:tr')[i]
                start=0
                for cell in xp(xmlrow,'./w:tc'):
                    span=int(next(iter(xp(cell,'./w:tcPr/w:gridSpan/@w:val')),1))
                    if start==j:
                        assert span==b, (i,j,span,b)
                        if a>1:
                            assert xp(cell,'./w:tcPr/w:vMerge/@w:val')==['restart']
                        break
                    start+=span
                else:
                    raise ValueError('missing cell %s,%s'%(i,j))
            cells += len(src)
        book = xp(root,'//w:bookmarkStart/@w:name')
        assert len(book)==len(set(book))
        anchors = xp(root,'//w:hyperlink/@w:anchor')
        assert set(anchors)<=set(book)
        ids=xp(root,'//w:bookmarkStart/@w:id')
        assert len(set(ids))==len(ids)
        same(ids,xp(root,'//w:bookmarkEnd/@w:id'),'bookmark ids')
        for obj in blocks:
            if obj['t'] in ('cap','tabtitle','refrow'):
                assert {'cap':'Figure','tabtitle':'Table','refrow':'Source'}[obj['t']]+str(obj['n']) in book
        cite_links=[]
        mentions=[]
        for el in xp(root,'//w:hyperlink[@w:anchor]'):
            label=docx_content(el)
            key=el.get(qn('w:anchor'))
            if label.isdigit():
                assert key=='Source'+label
                assert xp(el,'./w:r/w:rPr/w:vertAlign/@w:val')==['superscript']
                cite_links.append(key)
            else:
                match=CROSSREF.search('文献 '+label)
                assert match and key==crossref(match,book),(label,key)
                mentions.append(label)
        cites = [str(x['s']) for x in entries if x.get('t')=='cite']
        same(['Source'+i for s in cites for i in re.findall(r'\d+',s)],cite_links,'citations')
        refs = [int(b['n']) for b in blocks if b['t']=='refrow']
        same(list(range(1,len(refs)+1)),refs,'reference order')
        # The digits of a range are clickable endpoints, as in the article.
        # Compare their paragraph locations too, including figure captions.
        for b in blocks:
            nums=[d for node in walk(b) if node.get('t')=='cite'
                  for d in re.findall(r'\d+',str(node['s']))]
            if not nums:
                continue
            passages={clean(s) for s in expected(b)}
            group=[p for p,text in zip(nodes,texts) if text in passages]
            same(nums,[docx_content(e) for p in group for e in xp(p,'.//w:hyperlink[@w:anchor]')
                       if docx_content(e).isdigit()],'citations within paragraphs')
        for b in blocks:
            if b['t']!='refrow':
                continue
            key='Source'+str(b['n'])
            parent=xp(root,f'//w:bookmarkStart[@w:name="{key}"]/..')[0]
            same(clean(expected(b)[0]),clean(docx_content(parent)),key+' destination')
        for c in cites:
            for a,b in re.findall(r'(\d+)[–-](\d+)',c):
                assert set(range(int(a),int(b)+1))<=set(refs)
        links = [(docx_content(e),rels[e.get(qn('r:id'))]) for e in xp(root,'//w:hyperlink[@r:id]')]
        same([(visible(x),x['dest']) for b in blocks for x in walk(b) if x.get('func')=='link'
              and not any(x in list(walk(fn)) for fn in walk(b) if fn.get('func')=='footnote')],
             links,'source URLs')
        assert not xp(root,'//wp:anchor')
        images = xp(root,'//wp:inline')
        same([b['alt'] for b in blocks if b['t']=='im'], xp(root,'//wp:docPr/@descr'),'alt text')
        assert len(images)==sum(b['t']=='cap' for b in blocks)
        resolution = []
        for e in images:
            rid=xp(e,'.//a:blip/@r:embed')[0]
            with Image.open(BytesIO(z.read('word/'+rels[rid]))) as im:
                for dim,size in zip(('cx','cy'),im.size):
                    dpi=size*914400/int(xp(e,'./wp:extent/@'+dim)[0])
                    assert 299<=dpi<=301
                    resolution.append(dpi)
        notes=xp(root,'//w:footnoteReference')
        assert len(notes)==sum(x.get('func')=='footnote' for x in entries)
        if notes:
            note_root=ET.fromstring(z.read('word/footnotes.xml'))
            same([clean(visible(x['body'])) for x in entries if x.get('func')=='footnote'],
                 [clean(docx_content(e)) for e in xp(note_root,'//w:footnote[not(@w:type)]')],'footnotes')
        headers = xp(root,'//w:pPr/w:pStyle[starts-with(@w:val,"Heading")]')
        assert len(headers)==sum(b['t'] in ('titleline','sub') for b in blocks)
        assert len(xp(root,'//w:sdtPr/w:tag[@w:val="author"]'))==1
        return dict(count=len(target),nums=len(numbers(' '.join(target))),formulas=len(eqs),
                    displays=len(xp(root,'//m:oMathPara')),tables=len(tnodes),cells=cells,
                    captions=[b['n'] for b in blocks if b['t']=='cap'],
                    tabtitles=[b['n'] for b in blocks if b['t']=='tabtitle'],figs=len(images),
                    dpi=(round(min(resolution),1),round(max(resolution),1)),
                    heads=len(headers),notes=len(notes),cites=len(cites),anchors=len(cite_links),bookmarks=len(book),mentions=mentions,
                    refs=len(refs),links=len(links),sha256=digest(path))


def page_data(path,blocks):
    pages=[]
    starts=[]
    for i,b in enumerate(blocks):
        if i==0 or blocks[i-1]['t']=='pagebreak':
            starts.append(clean(expected(b)[0]))
    with pdf.PdfDocument(path) as doc:
        for i,pg in enumerate(doc,1):
            t=pg.get_textpage()
            try:
                x0,y0,x1,y1=pg.get_bbox()
                text=t.get_text_bounded(x0,54,x1,y1-54)
                lines = text.splitlines()
                if not lines or not re.search('[一-龥]',t.get_text_bounded()):
                    raise ValueError('No rendered Chinese on page '+str(i))
                if any(c in text for c in ['\ufffd','\u25a1']):
                    raise ValueError(f'Possibly missing glyph on page {i}')
                pgs = clean(t.get_text_bounded(x0,0,x1,54))
                assert pgs.endswith(f'{i}/{len(doc)}'), pgs
                matched = max((h for h in starts if clean(text).startswith(h)),key=len,default=None)
                pages.append(dict(num=i,heading=matched,first=lines[0],last=lines[-1]))
            finally:
                t.close()
    same(starts,[p['heading'] for p in pages if p['heading']],'page headings')
    return pages
