"""Word paragraph and table styles matching review/design.typ."""
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH as A, WD_LINE_SPACING as L, WD_TAB_ALIGNMENT
from docx.shared import Pt, Mm, RGBColor as RGB
from docx.oxml.ns import qn
from omml import elem

INK, MUTED, BLUE, TEAL, HAIR, PALE = '162C3B','485F6B','164D74','006C6D','ABC0C8','D8E2E6'
ROMAN, SONG = 'STIX Two Text','Songti SC'
SANS, HEI = 'Helvetica Neue','PingFang SC'
WIDTH = Mm(174)


def fonts(style, sans=False):
    style.font.name = SANS if sans else ROMAN
    rf = style.element.get_or_add_rPr().rFonts
    rf.attrib.clear()
    for field in ('ascii','hAnsi','cs'):
        rf.set(qn('w:'+field), SANS if sans else ROMAN)
    rf.set(qn('w:eastAsia'), HEI if sans else SONG)


def style(doc,name,size,leading,*,before=0,after=0,color=INK,align=A.LEFT,
          bold=False,italic=False,sans=False,keep=False,first=0,linked=True):
    s = (doc.styles[name] if name in doc.styles
         else doc.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH))
    if name != 'Normal':
        s.base_style = doc.styles['Normal']
    for attr in ('pPr','rPr'):
        e = s.element.find(qn('w:'+attr))
        if e is not None:
            s.element.remove(e)
    fonts(s,sans)
    s.font.size = Pt(size)
    s.font.bold, s.font.italic = bold, italic
    s.font.color.rgb = RGB.from_string(color)
    elem('w:lang',s.element.rPr,w_val='en-US',w_eastAsia='zh-CN')
    fmt = s.paragraph_format
    fmt.alignment = align
    fmt.first_line_indent = Pt(first)
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.widow_control = True
    fmt.keep_with_next = keep
    fmt.keep_together = linked
    if leading:
        fmt.line_spacing = Pt(leading)
        fmt.line_spacing_rule = L.EXACTLY
    else:
        fmt.line_spacing = 1.0
    props = s.element.get_or_add_pPr()
    for k in ['autoSpaceDE','autoSpaceDN','snapToGrid']:
        node = elem('w:'+k,w_val=0)
        props.insert_element_before(node,'w:spacing','w:ind','w:jc')
    if name.startswith('Heading '):
        elem('w:outlineLvl',props,w_val=int(name[-1])-1)
    return s


def border(p,side,color,size=5,space=4):
    cfg = p._p.get_or_add_pPr()
    b = elem('w:pBdr')
    elem('w:'+side,b,w_val='single',w_sz=size,w_space=space,w_color=color)
    cfg.insert_element_before(b,'w:spacing','w:ind','w:tabs','w:jc')


def mark(run,color=None,bold=None,sans=False,italic=None,sup=False):
    if sans:
        fonts(run, True)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color:
        run.font.color.rgb = RGB.from_string(color)
    if sup:
        run.font.superscript = True
    return run


def field(p,code):
    elem('w:fldChar',p.add_run()._r,w_fldCharType='begin')
    elem('w:instrText',p.add_run()._r).text = ' '+code+' '
    elem('w:fldChar',p.add_run()._r,w_fldCharType='separate')
    p.add_run('1')
    elem('w:fldChar',p.add_run()._r,w_fldCharType='end')


def setup(doc,title):
    sec = doc.sections[0]
    sec.page_width,sec.page_height = Mm(210),Mm(297)
    sec.left_margin = sec.right_margin = Mm(18)
    sec.bottom_margin = Mm(21)
    sec.top_margin = Mm(21)
    sec.header_distance = Mm(11.3)
    sec.footer_distance = Mm(11.1)
    grid = sec._sectPr.find(qn('w:docGrid'))
    if grid is not None:
        sec._sectPr.remove(grid)
    props = doc.core_properties
    props.author = props.last_modified_by = props.comments = ''
    props.title = title
    props.language = 'zh-CN'
    settings = doc.settings.element
    for item in settings.iter(qn('m:mathFont')):
        item.set(qn('m:val'),'STIX Two Math')
    for item in settings.iter(qn('w:compatSetting')):
        if item.get(qn('w:name'))=='compatibilityMode':
            item.set(qn('w:val'),'15')
    style(doc,'Normal',10.5,15.9,align=A.JUSTIFY,first=21,after=4,linked=False)
    style(doc,'Method Paragraph',10.5,15.4,align=A.JUSTIFY,first=21,after=3.5,linked=False)
    style(doc,'Model Paragraph',10,14.8,align=A.JUSTIFY,first=20,after=2.5,linked=False)
    style(doc,'Title',21,29,bold=True,sans=True,align=A.CENTER,keep=True)
    style(doc,'Subtitle',12,17,color=TEAL,sans=True,align=A.CENTER,keep=True,after=3)
    style(doc,'English Title',10.5,14,color=MUTED,italic=True,align=A.CENTER,after=2,keep=True)
    style(doc,'Author',10.5,15,sans=True,align=A.CENTER,after=9,keep=True)
    style(doc,'Summary',10,15,align=A.JUSTIFY,after=5)
    style(doc,'Keywords',9.5,14,after=10)
    style(doc,'Heading 1',15,21,bold=True,sans=True,after=6,keep=True)
    style(doc,'Heading 2',11.5,16,bold=True,sans=True,color=TEAL,before=5,after=4,keep=True)
    style(doc,'Heading 3',11.5,16,bold=True,sans=True,color=TEAL,before=5,after=4,keep=True)
    style(doc,'Display Formula',11,0,align=A.CENTER,after=4,keep=True)
    style(doc,'Figure',1,0,align=A.CENTER,keep=True,before=3,after=3)
    style(doc,'Caption',9,13,color=MUTED,align=A.JUSTIFY,after=6)
    style(doc,'Table Title',9.5,14,bold=True,before=3,after=4,keep=True)
    style(doc,'Column Heading',9,12,bold=True,sans=True,keep=True)
    style(doc,'Table Content',9.5,12.5)
    style(doc,'Table Note',9,13,color=MUTED,before=3,after=5,align=A.JUSTIFY)
    style(doc,'Acknowledgements',9.5,14,first=19,after=4,align=A.JUSTIFY)
    style(doc,'Footnote Text',9,13)
    bib = style(doc,'Bibliography',10,12.55,after=3.2,first=-23)
    bib.paragraph_format.left_indent = Pt(23)
    bib.paragraph_format.tab_stops.add_tab_stop(Pt(23))
    for key, area in [('Header',sec.header),('Footer',sec.footer)]:
        sty = style(doc,key,8.5,12,sans=True,color=MUTED)
        sty.paragraph_format.tab_stops.add_tab_stop(WIDTH,WD_TAB_ALIGNMENT.RIGHT)
        p = area.paragraphs[0]
        p.style = sty
        if key=='Header':
            mark(p.add_run('物理与人工智能'),TEAL,True)
            mark(p.add_run('   /   '),HAIR)
            p.add_run('研究论文\t'+title)
            border(p,'bottom',HAIR,4,5)
        else:
            p.add_run('空间物理　·　复杂网络　·　机器学习\t评阅稿　　')
            field(p,'PAGE')
            p.add_run(' / ')
            field(p,'NUMPAGES')
            border(p,'top',PALE,3,5)
