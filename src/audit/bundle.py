#!/usr/bin/env python3
"""Build a portable full ZIP plus independent, disjoint ZIPs in a NEW directory."""
import argparse
import contextlib
import gc
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import runpy
import sys
import tempfile
import time
import unicodedata
import zipfile

sys.dont_write_bytecode=True
import package

BASE=Path(__file__).resolve().parents[1]
LIMIT=45_000_000                  # strict upper bound, decimal bytes
FULL="evidence-full.zip"
SUMS="SHA256SUMS.txt"
NOTES="DELIVERY.txt"
PFX="evidence/"
INDEX=PFX+"SHA256SUMS"


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    with path.open("rb") as stream:
        h=hashlib.sha256()
        for chunk in iter(lambda:stream.read(512*1024),b""):
            h.update(chunk)
        return h.hexdigest()


def safe(k):
    p=PurePosixPath(k)
    require(k.startswith(PFX) and p.as_posix()==k and len(p.parts)>=2 and len(k)<210,"path")
    for v in p.parts:
        require(not v.startswith(".") and not v.endswith((" ",".")) and
                not re.search(r'[<>:"/\\|?*\x00-\x1f]',v) and
                not re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])",v.split(".")[0],re.I),"nonportable name")
    return unicodedata.normalize("NFC",k).casefold()


def source():
    # When repacking a verified distribution, preserve PACKAGE.md and the root index.
    # Unpacked source evidence is always sanitized using the explicit module list.
    if (BASE/"PACKAGE.md").exists() or (BASE/"SHA256SUMS").exists():
        package.verify(BASE)
        raw={f.relative_to(BASE).as_posix():f.read_bytes() for f in BASE.rglob("*") if f.is_file()}
        require({n.split("/",1)[0] for n in raw}==set(package.MODULES)|{"PACKAGE.md","SHA256SUMS"},
                "unexpected root item")
    else:
        raw=package.build(BASE)
        raw["SHA256SUMS"]=package.manifest(raw)
    data={PFX+k:v for k,v in raw.items()}
    require(len(set(map(safe,data)))==len(data),"case or normalization conflict")
    return data


def write_zip(path,keys,data):
    # No directory entries, comments or extras. ZIP32, fixed metadata, reproducible order.
    with zipfile.ZipFile(path,"x",allowZip64=False) as z:
        for k in sorted(keys):
            info=zipfile.ZipInfo(k,(1980,1,1,0,0,0))
            info.create_system=3
            info.external_attr=0o100644<<16
            z.writestr(info,data[k],compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with zipfile.ZipFile(path) as z:
        sizes={m.filename:m.compress_size+76+2*len(m.filename.encode("utf-8")) for m in z.infolist()}
    require(sum(sizes.values())+22==path.stat().st_size,"unexpected ZIP overhead")
    return sizes


def module(k):
    return k.split("/")[1] if k.count("/")>1 else "_index"


def groups(sizes,limit=LIMIT):
    capacity=limit-23     # 22-byte end record and strict inequality
    units={}
    for k in sizes:
        units.setdefault(module(k),[]).append(k)
    def cost(g):
        return sum(sizes[k] for k in g)
    items=[]
    for name,g in sorted(units.items()):
        # Peel off only the largest file(s) necessary. Keep the entire remainder together.
        rest=sorted(g,key=lambda k:(sizes[k],k))
        while cost(rest)>capacity:
            k=rest.pop()
            require(sizes[k]<=capacity,"file too large for a standalone part: "+k)
            items.append([k])
        if rest:
            items.append(rest)
    bins=[]
    for g in sorted(items,key=lambda x:(-cost(x),min(x))):
        options=[(capacity-cost(b)-cost(g),j) for j,b in enumerate(bins) if cost(b)+cost(g)<=capacity]
        if options:
            bins[min(options)[1]].extend(g)
        else:
            bins.append(g.copy())
    require(sum(map(len,bins))==len(sizes) and set().union(*map(set,bins))==set(sizes),"split coverage")
    return bins


def tree(root):
    result={}
    for f in root.rglob("*"):
        require(not f.is_symlink(),"no symlinks")
        if f.is_file():
            key=PFX+f.relative_to(root).as_posix()
            safe(key)
            result[key]=digest(f)
    return result


def check_archives(out,extract=False):
    lines=(out/SUMS).read_text(encoding="ascii").splitlines()
    hashes={}
    for line in lines:
        value,name=line.split("  ")
        require(re.fullmatch("[0-9a-f]{64}",value) and name not in hashes,"bad release digest")
        hashes[name]=value
    names=[FULL]+[f"evidence-part-{i:02}.zip" for i in range(1,len(hashes))]
    require(len(names)>1 and list(hashes)==names and set(p.name for p in out.glob("*.zip"))==set(names),
            "missing, duplicate or stale archive")
    expected={}
    pieces={}
    seen=set()
    parts={}
    for name in names:
        path=out/name
        require(not path.is_symlink() and digest(path)==hashes[name],"ZIP SHA mismatch "+name)
        if name!=FULL:
            require(path.stat().st_size<LIMIT,"part too large")
        acc=expected if name==FULL else pieces
        with zipfile.ZipFile(path) as z:
            require(z.infolist() and not z.comment,"empty ZIP or comment")
            for item in z.infolist():
                k=item.filename
                canonical=safe(k)
                require(k not in acc and not item.is_dir() and item.compress_type==zipfile.ZIP_DEFLATED and
                        item.external_attr>>16==0o100644 and not item.comment and not item.extra,"duplicate or metadata")
                if name==FULL:
                    require(canonical not in seen,"ambiguous ZIP name")
                    seen.add(canonical)
                else:
                    require(k in expected,"unknown part member")
                h=hashlib.sha256()
                with z.open(item) as f:
                    for block in iter(lambda:f.read(512*1024),b""):
                        h.update(block)
                acc[k]=h.hexdigest()
            if name==FULL:
                index=z.read(INDEX)
                computed="".join(f"{v}  {k[len(PFX):]}\n" for k,v in sorted(expected.items()) if k!=INDEX).encode()
                require(index==computed,"embedded root index")
            else:
                parts[name]=z.namelist()
    require(pieces==expected,"parts differ from full ZIP")
    if extract:
        require(not (out/"evidence").exists(),"candidate extraction already exists")
        with tempfile.TemporaryDirectory(prefix="full-",dir=out) as tmp:
            with zipfile.ZipFile(out/FULL) as z:
                z.extractall(tmp)
            require(tree(Path(tmp)/"evidence")==expected,"full ZIP extraction")
        for name in parts:
            with zipfile.ZipFile(out/name) as z:
                z.extractall(out)
    if (out/"evidence").exists():
        require(tree(out/"evidence")==expected,"combined extraction")
    print("PASS",len(expected),"members,",len(parts),"disjoint standalone ZIPs, root SHA256SUMS",expected[INDEX],flush=True)
    return expected,hashes,parts


def instructions(out,expected,hashes,parts):
    # The single-line command reads only names in the external digest file.
    cmd=("python -c \"from pathlib import Path as P; import hashlib,zipfile,sys; "
         "a=[(h,P(n)) for h,n in (l.split() for l in P('SHA256SUMS.txt').read_text().splitlines()) "
         "if n.startswith('evidence-part-')]; "
         f"len(a)=={len(parts)} and all(hashlib.sha256(p.read_bytes()).hexdigest()==h for h,p in a) or sys.exit('SHA-256 failed'); "
         "d=P('unpacked'); d.mkdir(); [zipfile.ZipFile(p).extractall(d) for h,p in a]\"")
    intro=[
        "地磁研究离线证据包","",
        f"完整包和 {len(parts)} 个独立分包任选一种。所有分包都需来自同一批。请保留本说明及 SHA256SUMS.txt。",
        "各分包都是标准 ZIP，成员互不重复，均小于 45,000,000 字节。不要拼接 ZIP 字节或让软件查找多卷格式。",
        f"两种方式均得到同一 evidence 目录，含 {len(expected)} 个文件，其中根清单记录 {len(expected)-1} 项。",
        "根清单 evidence/SHA256SUMS 的 SHA-256 为 "+expected[INDEX],"",
        "一、解压到短路径下的全新目录",
        "完整包直接解压一次。只用分包时，Windows 可对每个 ZIP 选择“全部提取”，把目标改为同一个空白工作目录，允许合并文件夹。",
        "macOS 可将每个 ZIP 放入各自空目录并双击，再将解出的 evidence 内各项拷到同一个新 evidence 中。遇同名文件夹时逐级打开并合并内容，勿整目录替换。遇同名文件请停止并核对批次。",
        "也可把所有分包和 SHA256SUMS.txt 放在一起，在所在目录执行下一整行，先校验分包，再合并到尚不存在的 unpacked/evidence。无需完整 ZIP。",
        cmd,"",
        "二、校验与离线复算",
        "Windows 无 python 命令时改用 py -3，macOS 改用 python3。命令只读取可信文件，解压命令仅用标准库，统计复核另需 NumPy 和 pandas。建议 Python 3.11、NumPy 2.x、pandas 2.2–2.3。",
        "在 Windows 下建议加 -X utf8，避免本地编码影响中文输出。请先比照下列 SHA-256。Windows 可用 PowerShell 的 Get-FileHash -Algorithm SHA256 文件名，macOS 可用 shasum -a 256 文件名。",
        "进入解出的 evidence 目录，所有日志文件另存至目录外，避免自动生成隐藏文件或缓存。",
        "python -X utf8 -B audit/verify_all.py",
        "仅检查目录清单、参数、补丁与已知隐私模式可用 python -B audit/package.py --verify。",
        "若同时持有完整 ZIP、全套分包及两个外部文本，可从 evidence 运行 python -B audit/bundle.py --verify ZIP所在目录。",
        "审计细节见 audit/README.md，重建实验见 audit/REPRODUCE.md。复核不下载数据、不重新训练。保留来源许可，衍生量可反推部分指数，不含原始台站档。","",
        "三、文件字节数与 SHA-256",
    ]
    for name,h in hashes.items():
        intro.append(f"{name}   {(out/name).stat().st_size}   {h}")
        if name in parts:
            labels=[]
            for m in sorted({module(k) for k in parts[name]}):
                section=[k for k in parts[name] if module(k)==m]
                excluded=sorted(k for k in expected if module(k)==m and k not in section)
                if not excluded:
                    labels.append("根清单和说明" if m=="_index" else m)
                elif len(excluded)<len(section):
                    labels.append(m+"（除 "+"、".join(k.split("/",2)[-1] for k in excluded)+"）")
                else:
                    labels.extend(k[len(PFX):] for k in section)
            intro.append("   "+"、".join(labels))
    return ("\r\n".join(intro)+"\r\n").encode("utf-8-sig")


def run_qa(out):
    root=out/"evidence"
    original=(sys.argv,sys.path[:],Path.cwd())
    try:
        os.chdir(root)
        script=root/"audit/verify_all.py"
        sys.argv=[str(script)]
        sys.path.insert(0,str(script.parent))
        for key in ("packcheck","package"):
            sys.modules.pop(key,None)
        with (out/"verify.log").open("x",encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                runpy.run_path(str(script),run_name="__main__")
    finally:
        sys.argv,sys.path[:],cwd=original
        os.chdir(cwd)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output",type=Path,help="new directory outside evidence")
    action.add_argument("--verify",type=Path,help="read-only check of both ZIP forms and external manifests")
    a=parser.parse_args()
    out=(a.output or a.verify).resolve()
    start=time.perf_counter()
    if a.output:
        require(__debug__ and not out.exists() and BASE not in out.parents,"need a new external directory and assertions")
        data=source()
        out.mkdir(parents=True,exist_ok=False)
        sizes=write_zip(out/FULL,data,data)
        paths=[out/FULL]
        for i,group in enumerate(groups(sizes),1):
            part=out/f"evidence-part-{i:02}.zip"
            write_zip(part,group,data)
            require(part.stat().st_size<LIMIT,"size cap")
            paths.append(part)
        (out/SUMS).write_bytes("".join(digest(p)+"  "+p.name+"\n" for p in paths).encode("ascii"))
        del data
        gc.collect()
        print("ZIP build %.2f s"%(time.perf_counter()-start),flush=True)
    expected,hashes,parts=check_archives(out,extract=bool(a.output))
    notes=instructions(out,expected,hashes,parts)
    if a.output:
        print("build incl. both extractions %.2f s"%(time.perf_counter()-start),flush=True)
        run_qa(out)
        require(tree(out/"evidence")==expected,"offline verification changed files")
        (out/NOTES).write_bytes(notes)
        print("PASS extracted offline verification; outputs unchanged")
    else:
        require((out/NOTES).read_bytes()==notes,"external description or file list changed")
    for name,h in hashes.items():
        print(name,(out/name).stat().st_size,h)
    print("elapsed %.2f s"%(time.perf_counter()-start))


if __name__=="__main__":
    main()
