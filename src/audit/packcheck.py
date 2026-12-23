"""只读发布前检查，仅列相对文件名和类别，绝不回显命中内容。"""
import argparse
import collections
import hashlib
import io
import json
from pathlib import Path
import re
import tokenize
import zipfile

RULES = {
    "本机路径": rb"(?i)(?:[a-z]:[\\/]+(?:users|anaconda[^\\/\s]*)[\\/]+|/(?:users|home|var/folders)/)[a-z0-9_.-]",
    "邮件地址": rb"(?i)\b[\w.+-]{1,70}@[\w.-]{1,100}\.[a-z]{2,10}\b",
    "凭据疑似": rb"(?i)(?:-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bsk-[a-z0-9_-]{24,}|\bAKIA[A-Z0-9]{16}|(?:password|api_key|secret_key|access_token)\s*[:=]\s*[\"'][^\s\"']{8,})",
}
RULES = {k:re.compile(v) for k,v in RULES.items()}
flags = collections.defaultdict(list)
mime = {".log",".jsonl",".py",".md",".txt",".patch",".json",".csv",".toml",".tsv",".lock",".yaml",".sh"}
totals = collections.Counter()
# Register only sealed modules with reviewed, read-only offline checks.
ADDED_CHECKS={
    "state":("state/state.py",),
    "state2":("state2/state2.py","audit/state_check.py"),
    "latency":("audit/common_alerts.py",),
    "readout":("readout/verify.py","audit/readout_check.py"),
    "blind":("audit/blind_pairs.py",), # archive and scores also checked by common_alerts.py
    "opportunity":("opportunity/verify.py","audit/opportunity_check.py"),
}
EXTRAS=("extdata","extension","jumps","lead","basdata","polar5","replication","replay","window","aecheck","polar","phase")+tuple(ADDED_CHECKS)
POLAR_CASES={f"polar/outputs/{t}_evidence.npz":n for t,n in (("ae",181),("dst",28))}
SCENARIOS=tuple(d for d in ADDED_CHECKS if d in {"latency","blind"})
SCENARIO_CASES={f"{d}/outputs/{name}.npz" for d in SCENARIOS for name in ("dst_evidence","regular")}
SIMPLE_DIGESTS={"polar",*SCENARIOS}
EXT_CASES={"extension/results/inference/"+k+".npz":n for k,n in
           (("full_2324",17482),("masked_2324",17482),("year_2025",8698))}
EXT_PACK="extension/results/extension_weights.zip"
EXT_NETS={f"weights/{m}_{s}" for m in ("gnn_identity","gnn_static_geo","gnn_dynamic_perm",
    "gnn_absolute","gnn_signed","nograph_station_gru","mlp_dst_sw") for s in (42,123,456)}
EXT_WEIGHTS={n+".npz" for n in EXT_NETS}|{"weights/ridge.npz"}


def scan_bytes(name,data):
    # Exclude actual Python @ operators, but scan addresses in strings and comments.
    if name.endswith(".py") and RULES["邮件地址"].search(data):
        lines=data.decode("utf-8").splitlines(keepends=True)
        for token in tokenize.tokenize(io.BytesIO(data).readline):
            if token.type==tokenize.OP and token.string=="@":
                i,j=token.start
                line=lines[i-1]
                lines[i-1]=line[:j]+" "+line[j+1:]
        return "".join(lines).encode()
    return data


def inspect(name,data):
    totals["text"] += 1
    probe=scan_bytes(name,data)
    for tag,pat in RULES.items():
        if pat.search(probe):
            flags[tag].append(name)
    if name.endswith(".py"):
        try:
            compile(data,"source","exec")
        except SyntaxError:
            flags["本解释器语法不兼容"].append(name)


def check_sum(file,expected):
    totals["manifest"]+=1
    if root.resolve() not in file.resolve().parents:
        flags["越界清单"].append("忽略包外路径")
        return
    if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
        flags["清单差异"].append(file.relative_to(root).as_posix())


def unwanted(p):
    return p.name.startswith("._") or p.name in {".DS_Store",".env","main.zip","SOPHIEdataset.csv"} or (
        p.suffix in {".pt",".pth",".npy",".npz",".pyc",".pem",".key"}) or bool(
        set(p.parts)&{".git",".venv","__MACOSX","__pycache__","raw","raw_wdc","raw_sophie"})


def scan(d):
    for f in sorted(d.rglob("*")):
        rel = f.relative_to(root)
        if f.is_symlink():
            flags["链接"].append(str(rel))
            continue
        if not f.is_file():
            continue
        totals["files"] += 1
        if unwanted(rel) and rel.as_posix() not in EXT_CASES and rel.as_posix() not in POLAR_CASES and rel.as_posix() not in SCENARIO_CASES:
            flags["非交付文件"].append(str(rel))
            continue
        if f.stat().st_size==0:
            if f.name!="__init__.py":
                flags["空文件"].append(str(rel))
        elif f.suffix==".zip":
            totals["zip"]+=1
            with zipfile.ZipFile(f) as z:
                for item in z.infolist():
                    p = Path(item.filename)
                    name = str(rel)+"!"+p.as_posix()
                    weights = str(rel)=="model/offline_dst.zip" and item.filename in {
                        "seed_42.npz","seed_123.npz","seed_456.npz"}
                    weights |= rel.as_posix()==EXT_PACK and item.filename in EXT_WEIGHTS
                    if p.is_absolute() or ".." in p.parts or (unwanted(p) and not weights):
                        flags["压缩包路径/内容"].append(str(rel))
                    elif p.suffix in mime and item.file_size<=10_000_000:
                        inspect(name,z.read(item))
        elif f.suffix in mime and f.stat().st_size<=10_000_000:
            inspect(str(rel),f.read_bytes())
        if f.name=="checksums.json" and d.name in {"model","extension"}|SIMPLE_DIGESTS:
            manifest=json.loads(f.read_text(encoding="utf-8"))
            for key,v in manifest.items():
                check_sum(f.parent/key,v if d.name in SIMPLE_DIGESTS else v["sha256"])
            extra = [x for x in d.rglob("*") if x.is_file() and x!=f and
                     str(x.relative_to(d)) not in manifest and not unwanted(x.relative_to(root))]
            if extra:
                flags[d.name+" 清单未覆盖"].append(f"{len(extra)} 个文件")
        if f.name=="SHA256SUMS" or f.name.endswith(".zip.sha256"):
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    digest,name = line.split(maxsplit=1)
                    check_sum(f.parent/name.lstrip("*"),digest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    root=parser.parse_args().root
    for folder in ("audit","data","physics","substorm","model","risk","pulse","short")+EXTRAS:
        if folder in EXTRAS and not (root/folder).is_dir():
            continue
        if (root/folder).is_dir():
            scan(root/folder)
        else:
            flags["缺目录"].append(folder)
    print("扫描统计",dict(totals))
    for key,names in sorted(flags.items()):
        uniq=sorted(set(names))
        print("REVIEW",key,len(names),", ".join(uniq[:12]),"…" if len(uniq)>12 else "")
    print("按文件识别，未检查图像、PDF 内容、大文本、嵌套压缩包和二进制体。")
    raise SystemExit(int(bool(flags)))
