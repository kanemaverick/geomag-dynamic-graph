"""Write editable paragraphs, captions, linked references, and tables."""
import re
import subprocess

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT, CONTENT_TYPE as CT
from docx.opc.part import XmlPart
from docx.opc.packuri import PackURI
from docx.shared import Pt,Mm
from docx.text.paragraph import Paragraph
from PIL import Image
from pypdf import PdfReader

from source import walk as walk_math, SRC, CHECK, RUNTIME, FILES, digest, rows, AUTHOR, CROSSREF, crossref
from omml import Formula, elem, visible
from layout import setup, mark, border, INK, TEAL, BLUE, HAIR, WIDTH


def inline(p, node, **fmt):
    if isinstance(node, (str,int,float)):
        if str(node):
            mark(p.add_run(str(node)),**fmt)
        return
    f = node['func']
    if f == 'sequence':
        # Coalesce ordinary spans, including spaces split by Typst, for easy editing.
        buffer = ''
        for child in node['children']:
            if child['func'] in ('text','space','symbol'):
                buffer += visible(child)
            else:
                inline(p,buffer,**fmt)
                buffer = ''
                inline(p,child,**fmt)
        inline(p,buffer,**fmt)
    elif f in ('text','space','symbol','h','op'):
        inline(p,visible(node),**fmt)
    elif f == 'styled':
        inline(p,node['child'],**fmt)
    elif f in ('emph','strong','super'):
        inline(p,node['body'],**{**fmt,{'emph':'italic','strong':'bold','super':'sup'}[f]:True})
    elif f == 'sub':
        p.add_run(visible(node)).font.subscript = True
    elif f == 'linebreak':
        p.add_run().add_break()
    elif f == 'equation':
        if not node['block'] and any(x in str(node) for x in ("'frac'", "'∑'", "'root'")):
            # A lone square root fits an ordinary text line. Complex roots need room to grow.
            simple = all(x.get('radicand',{}).get('func')=='symbol'
                         for x in walk_math(node) if x.get('func')=='root')
            from docx.enum.text import WD_LINE_SPACING
            if simple and "'frac'" not in str(node) and "'∑'" not in str(node):
                p.paragraph_format.line_spacing=Pt(16.5)
            else:
                p.paragraph_format.line_spacing = p.style.paragraph_format.line_spacing
                p.paragraph_format.line_spacing_rule=WD_LINE_SPACING.AT_LEAST
        Formula(p.style.font.size.pt).build(p,node)
    elif f == 'metadata' and node['value']['t']=='cite':
        for token in re.split(r'(\d+)', '['+str(node['value']['s'])+']'):
            if not token:
                continue
            run = mark(p.add_run(token),BLUE,sup=True)
            if token.isdigit():
                elem('w:hyperlink',p._p,w_anchor='Source'+token).append(run._r)
    elif f == 'link':
        rel = p.part.relate_to(node['dest'], RT.HYPERLINK, is_external=True)
        link = elem('w:hyperlink',p._p,r_id=rel)
        link.append(mark(p.add_run(visible(node)),**{**fmt,'color':BLUE})._r)
    elif f == 'footnote':
        footnote(p,node['body'])
    else:
        raise ValueError('Unknown inline '+repr(node))


def footnote(p, body):
    part = p.part
    try:
        notes = part.part_related_by(RT.FOOTNOTES)
    except KeyError:
        root = elem('w:footnotes')
        for n,k in ((-1,'separator'),(0,'continuationSeparator')):
            note = elem('w:footnote',root,w_id=n,w_type=k)
            elem('w:'+k,elem('w:r',elem('w:p',note)))
        notes = XmlPart(PackURI('/word/footnotes.xml'),CT.WML_FOOTNOTES,root,part.package)
        part.relate_to(notes,RT.FOOTNOTES)
    num = len(notes.element)-1
    elem('w:footnoteReference',mark(p.add_run(),sup=True)._r,w_id=num)
    note = elem('w:footnote',notes.element,w_id=num)
    para = Paragraph(elem('w:p',note),notes)
    elem('w:pStyle',para._p.get_or_add_pPr(),w_val='FootnoteText')
    elem('w:footnoteRef',mark(para.add_run(),sup=True)._r)
    para.add_run(' ')
    inline(para,body)


def bookmark(p,name,idx):
    elem('w:bookmarkStart',p._p,w_id=idx,w_name=name)


def endmark(p,idx):
    elem('w:bookmarkEnd',p._p,w_id=idx)


def pic(p,b,width):
    src = SRC/b['path']
    key = src.resolve().relative_to(SRC).as_posix()
    assert src.suffix.lower()=='.pdf' and key not in ('paper.pdf','supplement.pdf')
    if FILES[key] != digest(src):
        raise ValueError('Figure changed during export: '+key)
    pdf = PdfReader(src)
    assert len(pdf.pages)==1, src
    box = pdf.pages[0].mediabox
    ratio = float(box.height)/float(box.width)
    w = b['w']
    if w.endswith('%'):
        width *= float(w[:-1])/100
    elif w.endswith('pt'):
        width = min(width,Pt(float(w[:-2])))
    elif w != 'auto':
        raise ValueError(w)
    if b['ht'] != 'auto':
        width = min(width,Pt(float(b['ht'].removesuffix('pt')))/ratio)
    px = round(width/914400*300)
    image = CHECK / 'figures' / f'{FILES[key]}-{px}.png'
    image.parent.mkdir(exist_ok=True)
    if not image.exists():
        subprocess.run([str(RUNTIME/'bin/override/pdftoppm'),'-png','-singlefile',
                        '-scale-to-x',str(px),'-scale-to-y','-1',str(src),str(image.with_suffix(''))],
                       check=True)
    with Image.open(image) as data:
        assert abs(data.width-px)<=1 and abs(data.height/data.width-ratio)<.003
    shape = p.add_run().add_picture(str(image),width=round(width))
    shape._inline.docPr.set('descr',b['alt'])
    shape._inline.docPr.set('name',src.stem)


def table(doc,n):
    h,header,rules,cells = rows(n)
    cols = n['columns']
    r = [float(x.removesuffix('fr')) for x in cols]
    widths = [round(WIDTH * x/sum(r)) for x in r]
    align = n.get('align',['left'])
    t = doc.add_table(rows=h,cols=len(cols))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    pr = t._tbl.tblPr
    w = pr.find(qn('w:tblW'))
    w.set(qn('w:w'),str(WIDTH.twips))
    w.set(qn('w:type'),'dxa')
    margin = elem('w:tblCellMar')
    inset = n.get('inset',{})
    for side in ('top','left','bottom','right'):
        base = 4.5 if side in ('top','bottom') else 4
        pt = float(inset.get(side,str(base)+'pt').split()[-1].removesuffix('pt'))
        pt *= .51 if side in ('top','bottom') else .85
        if side in ('top','bottom') and any("'frac'" in str(c) for c in n['children']):
            pt=min(pt,1.45)
        elem('w:'+side,margin,w_w=round(pt*20),w_type='dxa')
    pr.insert_element_before(margin,'w:tblLook')
    for j,col in enumerate(t.columns):
        col.width = widths[j]
        for cell in col.cells:
            cell.width = widths[j]
    for i,row in enumerate(t.rows):
        props = row._tr.get_or_add_trPr()
        elem('w:cantSplit',props)
        if i < header:
            elem('w:tblHeader',props)
    for i,j,a,b,c in cells:
        cell = t.cell(i,j)
        if a>1 or b>1:
            cell = cell.merge(t.cell(i+a-1,j+b-1))
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        props = cell._tc.get_or_add_tcPr()
        edges = elem('w:tcBorders')
        props.insert_element_before(edges,'w:shd','w:vAlign')
        if i==0:
            elem('w:top',edges,w_val='single',w_sz=7,w_color=INK)
        if any(k==i+a and lo<=j<hi for k,lo,hi in rules):
            elem('w:bottom',edges,w_val='single',w_sz=6 if i+a==h else 4,
                 w_color=INK if i+a==h else HAIR)
            if a>1:
                # Word paints the bottom border of a merged header on the continuation row.
                continuation=t._tbl.tr_lst[i+a-1].tc_lst[j].get_or_add_tcPr()
                line=elem('w:tcBorders')
                continuation.insert_element_before(line,'w:vAlign')
                elem('w:bottom',line,w_val='single',w_sz=4,w_color=HAIR)
        if i==h-1 and n.get('fill') and c['body']['func']=='styled':
            props.insert_element_before(elem('w:shd',w_fill='EAF3F1',w_val='clear'),'w:vAlign')
        p=cell.paragraphs[0]
        p.style = 'Column Heading' if i<header else 'Table Content'
        p.alignment = {'left':A.LEFT,'right':A.RIGHT,'center':A.CENTER}[
            c.get('align',align[j%len(align)]).split()[0]]
        if i+a==h:
            p.paragraph_format.keep_with_next=True
        highlight = i>=header and c['body']['func']=='styled'
        inline(p,c['body'],**({'bold':True,'color':TEAL} if highlight else {}))


def make_doc(bs):
    doc = Document()
    setup(doc,visible(bs[0]['title']))
    section=''
    page = False
    for idx,b in enumerate(bs,1):
        kind = b['t']
        if kind=='pagebreak':
            page = True
            continue
        if kind=='table':
            assert not page
            table(doc,b['body'])
            continue
        p = doc.add_paragraph()
        if page:
            p.paragraph_format.page_break_before = True
            page=False
        if kind=='titleblock':
            p.style='Title'
            inline(p,b['title'])
            inline(doc.add_paragraph(style='Subtitle'),b['subtitle'])
        elif kind=='align':
            if visible(b['body'])==AUTHOR:
                p.style='Author'
                p.add_run('作者：')
                ctrl=elem('w:sdt',p._p)
                props=elem('w:sdtPr',ctrl)
                elem('w:alias',props,w_val='作者署名')
                elem('w:tag',props,w_val='author')
                elem('w:id',props,w_val=101)
                elem('w:text',props)
                elem('w:sdtContent',ctrl).append(p.add_run(AUTHOR.split('：')[-1])._r)
            else:
                p.style='English Title' if visible(b['body']).isascii() else 'Author'
                inline(p,b['body'])
        elif kind=='block':
            group = b['body']['children']
            label = ''.join(visible(x) for x in group[:2])
            match = re.match(r'^(摘　要|关键词)',label)
            if not match:
                p.style='Acknowledgements'
                inline(p,b['body'])
                continue
            name = match[0]
            if name=='摘　要':
                p.style='Summary'
                border(p,'top',TEAL,6,5)
            else:
                p.style='Keywords'
                border(p,'bottom',HAIR,4,5)
            p.paragraph_format.left_indent=p.paragraph_format.right_indent=Mm(2)
            inline(p,name,color=TEAL,bold=True,sans=True)
            tail = list(group)
            left = len(name)
            while left:
                token = tail.pop(0)
                text = visible(token)
                if len(text)>left:
                    tail.insert(0,dict(func='text',text=text[left:]))
                left=max(0,left-len(text))
            inline(p,dict(func='sequence',children=tail))
        elif kind=='titleline':
            n=str(b['n'])
            section=n
            p.style = 'Heading 2' if '.' in n else 'Heading 1'
            if n:
                bookmark(p,'Section'+n.replace('.','_'),idx)
                inline(p,n+'　',color=TEAL)
                endmark(p,idx)
            inline(p,b['name'],color=INK)
            if '.' in n:
                for run in p.runs:
                    run.font.size=Pt(14)
                p.paragraph_format.space_after=Pt(6)
                p.paragraph_format.space_before=Pt(0)
        elif kind=='sub':
            p.style = 'Heading 2' if re.match(r'^\d+\.\d+',visible(b['name'])) else 'Heading 3'
            if section in ('5','5.3','6'):
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
            number=re.match(r'^(\d+(?:\.\d+)+)',visible(b['name']))
            if number:
                bookmark(p,'Section'+number[1].replace('.','_'),idx)
            inline(p,b['name'])
            if number:
                endmark(p,idx)
        elif kind=='formula':
            p.style='Display Formula'
            if section in ('5','5.3'):
                p.paragraph_format.space_after=Pt(2)
            inline(p,b['body'])
        elif kind=='im':
            p.style='Figure'
            w = {'map.pdf':151,'network.pdf':151,'architecture.pdf':148,
                 'leadfig.pdf':157,'shortfig.pdf':155,'contrast.pdf':148}
            pic(p,b,Mm(w.get(b['path'],166)))
        elif kind in ('cap','tabtitle'):
            p.style='Caption' if kind=='cap' else 'Table Title'
            num = str(b['n'])
            prefix = b.get('k','表')
            bookmark(p,('Figure' if kind=='cap' else 'Table')+num,idx)
            inline(p,prefix+' '+num,color=TEAL,bold=True,sans=True)
            endmark(p,idx)
            p.add_run('　')
            inline(p,b['head'],color=INK,bold=True)
            if kind=='cap':
                p.add_run('　')
                inline(p,b['note'])
        elif kind=='note':
            p.style='Table Note'
            inline(p,b['body'])
        elif kind=='refrow':
            p.style='Bibliography'
            bookmark(p,'Source'+str(b['n']),idx)
            run=mark(p.add_run('['+str(b['n'])+']'),color=TEAL,bold=True,sans=True)
            run.font.size=Pt(9)
            endmark(p,idx)
            p.add_run('\t')
            inline(p,b['body'])
        elif kind=='text':
            if section in ('5','5.3','6'):
                p.style='Model Paragraph'
            elif section in ('3','10.2','7','11.4'):
                p.style='Method Paragraph'
            if idx>1 and bs[idx-2]['t']=='formula':
                p.paragraph_format.first_line_indent=Pt(0)
            if idx<len(bs) and bs[idx]['t']=='formula':
                p.paragraph_format.keep_with_next=True
            inline(p,b['body'])
        else:
            raise ValueError(b)
    link_mentions(doc)
    return doc


def link_mentions(doc):
    from copy import deepcopy
    names=set(doc._element.xpath('//w:bookmarkStart/@w:name'))
    for p in doc.paragraphs:
        if p.style.name.startswith('Heading '):
            continue
        if not list(CROSSREF.finditer(p.text)):
            continue
        # Inside a caption, skip only the leading number pointing to itself.
        start = 1 if p.style.name in ('Caption','Table Title') else 0
        for r in p.runs[start:]:
            if len(r._r.findall(qn('w:t')))!=1 or r._r.find(qn('w:tab')) is not None:
                continue
            txt=r.text
            offset=0
            def fragment(text):
                clone=deepcopy(r._r)
                t=clone.find(qn('w:t'))
                t.text=text
                t.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
                return clone
            for m in CROSSREF.finditer(txt):
                name=crossref(m,names)
                if name not in names:
                    raise ValueError('Unresolved cross-reference: '+m[0])
                if m.start()>offset:
                    r._r.addprevious(fragment(txt[offset:m.start()]))
                link=elem('w:hyperlink',w_anchor=name)
                link.append(fragment(m[0]))
                r._r.addprevious(link)
                offset=m.end()
            if offset:
                if offset<len(txt):
                    r._r.addprevious(fragment(txt[offset:]))
                p._p.remove(r._r)
