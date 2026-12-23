"""Rebuild the Word review copy using the dedicated Codex runtime."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import tempfile
import subprocess
import sys

from source import (FILES, RUNTIME, CHECK, DEST, SKILL, SRC, get_paper,
                    blocks, digest)
from writer import make_doc
from audit import check_docx, page_data


def font_env():
    """Point only the renderer subprocess at the necessary system fonts."""
    if os.getenv('GEOMAG_FONT_DIR'):
        fonts=Path(os.environ['GEOMAG_FONT_DIR']).expanduser().resolve(strict=True)
    else:
        fonts=system_fonts()
    return renderer_env(fonts)


def system_fonts():
    fonts = CHECK/'fonts'
    fonts.mkdir(exist_ok=True)
    sysfonts = Path('/System/Library/Fonts')
    pingfang = list(Path('/System/Library/AssetsV2').glob(
        'com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc'))
    files = [sysfonts/'Hiragino Sans GB.ttc',sysfonts/'HelveticaNeue.ttc',
             sysfonts/'Supplemental/Songti.ttc', *sorted((sysfonts/'Supplemental').glob('STIXTwo*')),
             pingfang[0] if pingfang else sysfonts/'PingFang.ttc']
    for src in files:
        src = src.resolve(strict=True)
        link = fonts/src.name
        if link.is_symlink() and link.resolve()!=src:
            link.unlink()
        if not link.exists():
            link.symlink_to(src)
    return fonts


def renderer_env(fonts):
    fc = CHECK/'fonts.conf'
    cache = CHECK/'cache'
    cache.mkdir(exist_ok=True)
    from xml.sax.saxutils import escape
    fc.write_text(f'<fontconfig><dir>{escape(str(fonts))}</dir>'
                  f'<cachedir>{escape(str(cache))}</cachedir></fontconfig>')
    return {**os.environ,'FONTCONFIG_FILE':str(fc),'FONTCONFIG_PATH':str(CHECK),
            'XDG_CACHE_HOME':str(cache),'PATH':str(RUNTIME/'bin/override')+':'+os.environ['PATH']}


def render(path):
    out = CHECK/'render'
    out.mkdir(exist_ok=True)
    for f in out.glob('page-*.png'):
        if f.stem[5:].isdigit():
            f.unlink()
    (out/'paper.pdf').unlink(missing_ok=True)
    # render_docx resolves the bundled soffice from sys.executable.
    assert (RUNTIME/'bin/override/soffice').is_file()
    subprocess.run([sys.executable,str(SKILL/'render_docx.py'),str(path),
                    '--output_dir',str(out),'--emit_pdf','--dpi','96'],check=True,env=font_env())
    return out/'paper.pdf'


def report(a,pages,version,review=''):
    sections = [p for p in pages if p['heading']]
    checks = '\n'.join(f"| {p['num']} | {p['first'].strip() if p['heading'] else '（续页）'} | {p['last'][-22:].replace('|','丨')} |"
                       for p in pages)
    status = ('已按 100% 显示比例逐页检查本次渲染的全部页面。'+review if review
              else '本次已完成自动检查，逐页目视复核待记录。')
    return f"""# 主论文 Word 稿核对记录

导出于 {version}（北京时间）。来源为本次读取的 `review/paper.typ` 和它引用的章节、数据表与独立插图。未转换补充材料。

## 版式与阅读

捆绑的 LibreOffice 无界面版经 documents 技能的 render_docx.py 渲染，得到 A4 共 {len(pages)} 页。原稿分成 {len(sections)} 个分页单元。{status}

保留原稿分节和编号。根据 Word 字体度量调整版心、行距和少数插图的显示宽度。署名栏留空，可在 Word 中替换下划线。没有在 Microsoft Word 桌面版复核，其他字体或设备可能改变分页。

## 从保存文件回读的结果

- 全文 {a['heads']} 个原生分级标题。按顺序比较 {a['count']} 个非空段落及表格单元，忽略排版空白，其余可见文字、符号及数值与 Typst 求值结果一致。
- 共 {a['tables']} 张原生表格，{a['cells']} 个源单元格。逐格比较文字、数值和顺序，核对表头行数、横向跨列数与纵向合并后有效单元格数。原稿表号为 {'、'.join(map(str,a['tabtitles']))}。
- 共 {a['formulas']} 个原生 OMML 公式，其中独立公式 {a['displays']} 个，公式图片 0 个。核查可见符号、分式、根号、重音、上下标和时间参数的结构。
- 共 {a['figs']} 幅嵌入式 PNG，来自对应的单页矢量 PDF，按实际尺寸为 {a['dpi'][0]} 至 {a['dpi'][1]} dpi。核对图片替代文字和图注数量。原稿图号为 {'、'.join(map(str,a['captions']))}。
- 保留 {a['cites']} 处上标引文、{a['refs']} 条参考文献、{a['anchors']} 个引文数字跳转及 {a['links']} 处原文外链。验证链接显示文字、地址和内部书签。核对 {a['bookmarks']} 个书签和 {len(a['mentions'])} 处正文交叉引用。原稿脚注 {a['notes']} 个。未联网检查网页有效性，也未复算实证结果。

## 分页记录

按渲染结果列示各页起始标题和页末摘录。末尾内容仅用于定位版面。

| 页码 | 页首 | 页末 |
| ---: | --- | --- |
{checks}

## 文件校验

本次输入共 {len(FILES)} 个文件，其中 Typst 文件 {sum(k.endswith('.typ') for k in FILES)} 个，CSV 文件 {sum(k.endswith('.csv') for k in FILES)} 个。各源文件的 SHA-256 保存在工具目录的 `.check/run.json`。导出过程只读原稿。

Word 文件 SHA-256 为 `{a['sha256']}`。
"""


def guard(dest):
    owned=CHECK/'owned.json'
    record=json.loads(owned.read_text()) if owned.is_file() else {}
    if dest.is_symlink() or (dest.exists() and record.get(dest.name)!=digest(dest)):
        raise FileExistsError('Untracked or edited file protected. Use a new GEOMAG_WORD directory: '+str(dest))
    return record


def publish(src,dest):
    record=guard(dest)
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
        f.write(src.read_bytes())
    temp=Path(f.name)
    try:
        guard(dest)
        temp.replace(dest)
        record[dest.name]=digest(src)
        (CHECK/'owned.json').write_text(json.dumps(record))
    finally:
        temp.unlink(missing_ok=True)


def main():
    if not __debug__:
        raise RuntimeError('Do not disable assertions.')
    if DEST.is_relative_to(SRC) or DEST.is_relative_to(CHECK):
        sys.exit('Choose a GEOMAG_WORD directory outside review and the local cache.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviewed',metavar='NOTE',help='Record the completed visual inspection of the latest unchanged export.')
    parser.add_argument('--check-only',action='store_true',help='Check for source edits since last export.')
    args=parser.parse_args()
    if Path(sys.executable).resolve()!=(RUNTIME/'python/bin/python').resolve():
        sys.exit('Please use the bundled Python under codex-primary-runtime.')
    if not args.check_only:
        guard(DEST/'paper.docx')
        guard(DEST/'validation.md')
    run=CHECK/'run.json'
    path=CHECK/'paper.docx'
    if args.check_only or args.reviewed:
        meta=json.loads(run.read_text())
        FILES.update(meta['files'])
        changed=[k for k,v in FILES.items() if not (SRC/k).is_file() or digest(SRC/k)!=v]
        if changed:
            print('Main source changed after export:',changed)
        else:
            print('All tracked source hashes match.')
        assert digest(DEST/'paper.docx')==digest(path)==meta['audit']['sha256']
        if args.check_only:
            return 1 if changed else 0
        for k,v in meta['renders'].items():
            assert digest(CHECK/'render'/k)==v
        a,pages,version=meta['audit'],meta['pages'],meta['version']
    else:
        if os.getenv('CODEX_MEMORY_CLASS')!='heavy':
            sys.exit('Use CODEX_MEMORY_CLASS=heavy for export.')
        version=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
        bs=list(blocks(get_paper()))
        make_doc(bs).save(path)
        a=check_docx(path,bs)
        print(a,flush=True)
        if a['notes']:
            subprocess.run([sys.executable,str(SKILL/'scripts/footnotes_report.py'),
                            str(path),'--require-footnotes'],check=True)
        rendered=render(path)
        pages=page_data(rendered,bs)
        pngs={f.name:digest(f) for f in rendered.parent.glob('page-*.png')}
        assert len(pngs)==len(pages)
        changed=[k for k,v in FILES.items() if digest(SRC/k)!=v]
        if changed:
            raise RuntimeError(f'Source changed during export: {changed}. Please rerun.')
        run.write_text(json.dumps(dict(version=version,files=FILES,audit=a,pages=pages,renders=pngs),
                                  ensure_ascii=False,indent=2))
        DEST.mkdir(exist_ok=True,parents=True)
        print('Extra continuation pages:',[p['num'] for p in pages if not p['heading']])
    (CHECK/'validation.md').write_text(report(a,pages,version,args.reviewed))
    if not args.reviewed:
        publish(path,DEST/'paper.docx')
    publish(CHECK/'validation.md',DEST/'validation.md')
    print('Published',len(pages),'pages to',DEST)
    return 0


if __name__=='__main__':
    sys.exit(main())
