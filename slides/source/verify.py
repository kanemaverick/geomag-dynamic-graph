"""Read-only release checks for a locally authored PowerPoint and its PDF."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from collections import Counter
import json,re,sys,hashlib,subprocess,unicodedata
from lxml import etree as ET
from PIL import Image
import pdfplumber
BASE=Path(__file__).resolve().parent
ASSETS=BASE/'assets'
RELEASE=Path(sys.argv[sys.argv.index('--release')+1]) if '--release' in sys.argv else None
REV=sys.argv[1]
BUILD=BASE/'build'
PPTX=BASE/'checked'/f'{REV}.pptx'
PDF=BUILD/REV/f'{REV}.pdf'
SCRIPT=BUILD/f'{REV}.md'
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
if '--release' in sys.argv:
 for sample,file in [(PPTX,'slides.pptx'),(PDF,'slides.pdf'),(SCRIPT,'讲解稿.md')]:
  assert digest(sample)==digest(RELEASE/file),file
print('PPTX',digest(PPTX),'PDF',digest(PDF))
n={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def txt(e):return ''.join(e.xpath('.//a:t/text()',namespaces=n))
def simplify(s):return ''.join(unicodedata.normalize('NFKC',s).split())
info=json.loads((BUILD/f'{REV}.validation.json').read_text())
assert info['finalSha256']==digest(PPTX)
assert info['packageIntegrity']['finding_count']==info['presentationLayout']['finding_count']==info['presentationLayout']['warning_count']==0
assert info['firstPartyImport']['passed'] and info['firstPartyImport']['slideCount']==13
assert info['nativeTableArithmetic']['native_table_count']==5
spec=json.loads((BUILD/f'{REV}.json').read_text())
assert len(spec)==13 and sum(i['time'] for i in spec)==595 and spec[11]['time']==47
script=SCRIPT.read_text()
sections=re.split(r'^## ',script,flags=re.M)
assert len(sections)==15 and '9 分 55 秒' in sections[0]
for i,p in enumerate(spec,1):
 assert sections[i].startswith(f'{i:02d}　')
 assert sections[i].split('\n\n')[2:-2]==p['cues'],(i,sections[i].split('\n\n'))
assert '最后换一个时间尺度' not in script
assert '注意力加权均值、逐维最大值和标准差' in ''.join(spec[4]['sources'])
assert all(t in ''.join(spec[11]['sources']) for t in ['S9.5','S9.8','表 14','图 21','+0.115','−0.092','−1.687','p = 0.219','105 个 7 日块','48 小时块'])
assert all(t in ''.join(spec[11]['cues']) for t in ['17 场','13 场','59 次虚警','并不明确'])
assert '当前指数可用' in spec[12]['cues'][0] and '都没有增加早报' in spec[12]['cues'][0]
assert spec[0]['title']=='地磁台站动态耦合与磁暴短时预警' and spec[0]['sub']=='全球 68 站与 SuperMAG 极区观测的图神经网络检验'
# Source rectangles are pixel bounds on original unaltered PNG files, right/bottom exclusive.
imgs={1:[('briefcase',(0,0,1883,660))],2:[('storm',None)],3:[('map',(0,85,1380,805)),('basmap',(0,80,856,860))],4:[('network',(945,651,1883,1172))],5:[('architecture',None)],7:[('leadfig',None)],8:[('briefcase',(0,685,1883,1402))],9:[('polarfig',None)],10:[('statefig',None)],11:[('replayfig',(943,0,1883,1112))]}
tables={};visible={};pcount=0
with ZipFile(PPTX) as z,pdfplumber.open(PDF) as pdf:
 assert z.testzip() is None
 assert len(pdf.pages)==13
 xml=lambda key:ET.fromstring(z.read(key))
 pres=xml('ppt/presentation.xml')
 assert len(pres.xpath('//p:sldIdLst/p:sldId',namespaces=n))==13
 size=pres.find('p:sldSz',n)
 assert (int(size.get('cx')),int(size.get('cy')))==(12192000,6858000)
 for i,p in enumerate(spec,1):
  slide=xml(f'ppt/slides/slide{i}.xml')
  notes=xml(f'ppt/notesSlides/notesSlide{i}.xml')
  rels={node.get('Id'):node.get('Target').lstrip('/') for node in xml(f'ppt/slides/_rels/slide{i}.xml.rels')}
  assert any('slideLayout'+('7' if i==1 else '8')+'.xml' in d for d in rels.values())
  assert f'ppt/notesSlides/notesSlide{i}.xml' in rels.values()
  paras=notes.xpath('.//p:sp[p:nvSpPr/p:nvPr/p:ph[@type="body"]]/p:txBody/a:p',namespaces=n)
  strings=[txt(a) for a in paras]
  assert strings==['Notes',*p['cues'],'','','Sources',*p['sources']],(i,strings)
  for node,st in zip(paras,strings):
   if st in ('Notes','Sources'):
    assert node.xpath('./a:r/a:rPr[@b="1"]',namespaces=n) and not node.xpath('./a:pPr/a:buChar',namespaces=n)
   elif st:
    assert node.xpath('./a:pPr/a:buChar[@char="•"]',namespaces=n)
  for name,key in [('Title','title'),('Subtitle','sub'),('Source','credit')]:
   item=slide.xpath(f'.//p:sp[p:nvSpPr/p:cNvPr[@name="{name}"]]',namespaces=n)
   assert len(item)==1 and txt(item[0])==p[key]
  visible[i]=txt(slide)
  assert not re.search(r'[:：;；□�]',visible[i]),i
  pg=pdf.pages[i-1]
  assert abs(pg.width/pg.height-16/9)<0.0001
  assert len(pg.chars)>20
  assert all('PingFangSC' in ch['fontname'] for ch in pg.chars)
  margins=(min(c['x0'] for c in pg.chars),pg.width-max(c['x1'] for c in pg.chars),min(c['top'] for c in pg.chars),pg.height-max(c['bottom'] for c in pg.chars))
  assert min(margins)>8,margins
  pdftext=simplify(''.join(ch['text'] for ch in pg.chars))
  pptxtext=simplify(visible[i]+(str(i) if i>1 else ''))
  assert Counter(pdftext)==Counter(pptxtext),(i,Counter(pdftext)-Counter(pptxtext),Counter(pptxtext)-Counter(pdftext))
  assert simplify(p['title']) in pdftext and simplify(p['sub']) in pdftext
  entries=slide.xpath('.//a:tbl',namespaces=n)
  if entries:
   assert len(entries)==1
   tables[i]=[[txt(cell) for cell in row.findall('a:tc',n)] for row in entries[0].findall('a:tr',n)]
   assert all(simplify(t) in pdftext for row in tables[i] for t in row)
  blips=slide.xpath('.//p:pic/p:blipFill/a:blip/@r:embed',namespaces=n)
  assert len(blips)==len(imgs.get(i,[]))==len(pg.images)
  for rid,(name,rect),pdf_image in zip(blips,imgs.get(i,[]),pg.images):
   with Image.open(ASSETS/(name+'.png')) as src, Image.open(BytesIO(z.read(rels[rid]))) as pic:
    original=src.crop(rect) if rect else src
    assert original.size==pic.size==pdf_image['srcsize']
    assert original.mode==pic.mode=='RGB'
    assert original.tobytes()==pic.tobytes(),(i,name)
    assert pic.tobytes()==pdf_image['stream'].get_data(),(i,name,'PDF changed image content')
    assert abs((pdf_image['width']/pdf_image['height'])/(pic.width/pic.height)-1)<0.001
    pcount+=1
  print('slide',i,'notes',len(p['cues']),'sources',len(p['sources']),'images',len(blips),'tables',len(entries),'PDF margins pt',tuple(round(v,1) for v in margins))
  pg.close()
assert pcount==11
assert list(tables)==[3,5,6,12,13]
assert tables[3][1:]==[['全球 WDC','2012–2021','2022','2023–2024','17,482'],['极区 SuperMAG','1997–2004','2005','2006–2008','26,242']]
assert all(a in visible[3] for a in ['0 < p < 90%', '0 < p < 50%', '50% ≤ p < 90%', '无观测', '无数据']) and visible[3].count('p ≥ 90%')==2
assert all(a in visible[5] for a in ['磁场三分量','磁纬','磁地方时','太阳风','12 小时','当前和历史 Dst','91,387','1、2、3 小时'])
assert tables[6][-1]==['实测动态图','4.003','6.807','9.026','6.612']
for row in tables[6][1:]:
 assert abs(sum(map(float,row[1:4]))/3-float(row[-1]))<0.001,row
assert tables[12][1:]==[
 ['有最新 Dst','6.612','−0.026','−0.059 至 +0.005','101','32','69','9'],
 ['晚到 1 小时','7.424','−0.025','−0.057 至 +0.009','95','25','70','6'],
 ['无历史 Dst','12.288','−0.582','−0.985 至 −0.144','92','33','59','17']]
for row in tables[12][1:]:
 alerts,hits,false,early=map(int,row[-4:])
 assert alerts==hits+false and 0<=early<=hits<=50
assert all(t in visible[12] for t in ['≤ −50 nT','由阴转阳且前两小时未发报','第 7 页','24 小时合并','−0.228 至 +0.007 nT','三个随机种子中有一个结果相反','7 日分块'])
assert all(t in visible[13] for t in ['当前指数可用时','两项主检验','24 小时合并','3 小时冷却'])
assert [row[2:] for row in tables[13][1:]]==[['50','10','10'],['181','6','6']]
assert all(t in visible[7] for t in ['50 场','33 场','10 场','23 场','32 场','46 次','13 次','24 小时'])
assert all(t in visible[10] for t in ['1.263 nT','6.15 nT','534 个预报起点','500 nT','3 小时','41 场','50 场','6 场'])
assert round(417/903*100,1)==46.2 and round(218/903*100,1)==24.1
assert 23+8+2==33 and 8+2==10 and 33+13==46 and 33+17==50
assert round(-272.2-(-406),1)==133.8 and 7448+18260+534==26242
print('Verified all 13 slides and notes, 5 native tables, 11 original pixel-exact exhibits, and matching PDF text and figures.')
