#!/usr/bin/env python3
"""在新目录制作可移植副本。只处理明列模块，不访问实验仓库、训练输入或网络。"""
import argparse
import ast
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile

sys.dont_write_bytecode = True
from packcheck import SCENARIOS, SCENARIO_CASES, RULES, scan_bytes, EXTRAS, POLAR_CASES, SIMPLE_DIGESTS, EXT_CASES, EXT_NETS, EXT_PACK, EXT_WEIGHTS

CORE = ("audit","data","physics","model","risk","pulse","short","substorm")
MODULES = CORE + EXTRAS
OMIT = {"phase/phase-replay.zip","substorm/review.zip","substorm/review.zip.sha256","model/checksums.json",
        "short/SHA256SUMS","audit/packcheck.log","audit/SHA256SUMS"}
SKIP = {"__MACOSX","__pycache__","raw","raw_wdc","raw_sophie","private",".git",".venv",
        "node_modules","Thumbs.db","desktop.ini","main.zip","SOPHIEdataset.csv"}
TEXT = {".py",".md",".csv",".tsv",".txt",".log",".json",".jsonl",".geojson",".patch",
        ".toml",".lock",".sha256",".yaml",".yml",".sh",".rst",".tex",".bib",".html"}


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def safe(name):
    p=PurePosixPath(name)
    require(not p.is_absolute() and ".." not in p.parts and "\\" not in name
            and ":" not in name and "\n" not in name, "禁止越界路径")
    return p


def encoded(obj):
    return (json.dumps(obj,ensure_ascii=False,indent=2)+"\n").encode()


def inspect(data,name):
    probe=scan_bytes(name,data)
    for key,rx in RULES.items():
        require(not rx.search(probe),f"{name} 有待审查的{key}，未回显原文")
    if name.endswith(".py"):
        compile(data,"source","exec")


def inspect_binary(data,name):
    # 限定为可识别的明文痕迹。检查 gzip 内容时分块解压，保留边界重叠。
    if name.endswith(".gz"):
        require(name.endswith(".csv.gz"),"未知压缩数据类型")
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            tail=b""
            while True:
                block=stream.read(1<<19)
                if not block:
                    break
                part=tail+block
                if any(k in part for k in (b"@",b"\\",b"/",b"PRIVATE KEY",b"AKIA",b"sk-",b"password",b"api_key",b"access_token",b"secret_key")):
                    inspect(part,name)
                tail=part[-256:]
    elif name.endswith((".pdf",".png")):
        # 图片中网址与邮件地址只查字面量，不宣称 OCR 或 PDF 全文检查。
        for match in re.finditer(rb"[ -~]{6,}",data):
            if any(c in match[0] for c in (b"@",b"/",b"\\",b"PRIVATE KEY")):
                inspect(match[0],name)


def manifest(items):
    return "".join(f"{hash_bytes(b)}  {k}\n" for k,b in sorted(items.items())).encode()


def numeric_members(raw, expected=None, labels_by_key=None):
    # Never unpickle or execute. Strings are restricted to fixed names or a known CSV fingerprint.
    if labels_by_key is None:
        labels_by_key={"models":"persistence ridge_index_sw mlp_index_sw nograph_station_gru gnn_identity gnn_static_qd gnn_dynamic_perm gnn_dynamic_obs".split()}
    result={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for info in z.infolist():
            n=info.filename
            require(re.fullmatch(r"[A-Za-z0-9_.]+\.npy",n) and n[:-4] not in result and
                    info.file_size<(16_000_000 if expected else 2_000_000),"未知数值数组")
            b=z.read(n)
            require(b[:6]==b"\x93NUMPY" and b[6] in (1,2,3),"NPY 头")
            j=10 if b[6]==1 else 12
            end=j+int.from_bytes(b[8:j],"little")
            require(end<4096,"NPY 头长度")
            meta=ast.literal_eval(b[j:end].decode("ascii").strip())
            dtype,shape=meta["descr"],meta["shape"]
            sizes={"<f4":4,"<f8":8,"<M8[h]":8,"<i8":8}
            if expected:
                sizes.update({"<i4":4,"|u1":1,"<u2":2,"|b1":1,"<U19":76})
                require(expected.get(n[:-4])==(dtype,shape),"衍生档类型或形状异常 "+n)
                if n[:-4] in labels_by_key:
                    width=max(map(len,labels_by_key[n[:-4]]))
                    require(dtype=="<U"+str(width),"字符串宽度不符")
                    sizes[dtype]=4*width
            require(dtype in sizes,"非许可数组类型")
            num=1
            for dim in shape:
                require(type(dim) is int and (dim>0 or (expected and dim==0)),"数组维度")
                num*=dim
            require(len(b)-end==num*sizes[dtype],"NPY 大小")
            if dtype.startswith("<U"):
                step=sizes[dtype]
                labels=[b[i:i+step].decode("utf-32-le").rstrip(chr(0)) for i in range(end,len(b),step)]
                require(labels==labels_by_key.get(n[:-4]),"模型顺序或来源摘要不符")
            result[n[:-4]]=dtype,shape,num
    return result


def polar_assets(files):
    n=26242
    for filename,count in POLAR_CASES.items():
        target=PurePosixPath(filename).stem.split("_")[0]
        allowed={"errors":("<f8",(8,3,n,3)),"moments":("<f8",(8,4,4,5,3)),"t_start":("<M8[h]",(n,)),
                 "indices":("<i4",(n,)),"ready":("|b1",(n,)),"events":("<i8",(count,)),"left":("<i4",(0,)),
                 "signals":("|b1",(8,4,n,3)),"nodes":("|u1",(n,)),"edges":("<u2",(n,)),
                 "models":("<U19",(8,)),"seeds":("<i4",(3,))}
        require(set(numeric_members(files[filename],allowed))==set(allowed),"极区衍生档字段")
        meta=json.loads(files[f"polar/outputs/{target}_audit.json"])
        require(hash_bytes(files[filename])==meta["sha256"],"极区存档摘要")
    frozen=json.loads(files["aecheck/aecheck/frozen.json"])
    require(frozen["source_manifest_sha256"]==hash_bytes(files["basdata/omni_sources.json"]),"AE 来源清单摘要")


def scenario_assets(files):
    n=17482
    tail="nograph_station_gru gnn_identity gnn_static_geo gnn_dynamic_perm gnn_dynamic_obs".split()
    base="persistence ridge_dst_sw mlp_dst_sw".split()+tail
    key=hash_bytes(files["model/final_test/predictions_test.csv.gz"])
    for module in SCENARIOS:
        folder=module+"/outputs/"
        regs={"absolute_errors":("<f8",(8,n,3)),"signals":("|b1",(2,4,n,3)),
              "indices":("<i8",(n,)),"regular_models":("<U19",(8,)),"source_sha256":("<U64",())}
        names={"regular_models":base,"source_sha256":[key]}
        require(set(numeric_members(files[folder+"regular.npz"],regs,names))==set(regs),"常规预测衍生档字段")
        codes=json.loads(files[folder+"dst_config.json"])["model_order"]
        require(len(codes)==8 and codes[3:]==tail and all(re.fullmatch("[a-z0-9_]{1,30}",v) for v in codes),
                "附加实验模型代码")
        if module=="latency":
            require(codes[:3]==["persistence","ridge_index_sw","mlp_index_sw"],"延迟模型代码")
        if module=="blind":
            require(codes[:3]==["train_mean","ridge_sw","mlp_sw"],"无历史组模型代码")
        allowed={"errors":("<f8",(8,4,n,3)),"moments":("<f8",(8,4,3,6,3)),"t_start":("<M8[h]",(n,)),
                 "indices":("<i4",(n,)),"ready":("|b1",(2,n)),"signals":("|b1",(2,8,4,n,3)),
                 "nodes":("|u1",(n,)),"edges":("<u2",(n,)),"seeds":("<i4",(3,)),
                 "models":("<U"+str(max(map(len,codes))),(8,)),"events0":("<i8",(50,)),
                 "events1":("<i8",(17,)),"left0":("<i4",(0,)),"left1":("<i4",(0,))}
        raw=files[folder+"dst_evidence.npz"]
        require(set(numeric_members(raw,allowed,{"models":codes}))==set(allowed),"附加实验衍生档字段")
        require(hash_bytes(raw)==json.loads(files[folder+"dst_audit.json"])["sha256"],"附加实验档案摘要")


def checksum_table(module,entries):
    if module in SIMPLE_DIGESTS:
        return {k:hash_bytes(v) for k,v in sorted(entries.items())}
    return {k:{"bytes":len(v),"sha256":hash_bytes(v)} for k,v in sorted(entries.items())}


def extension_assets(files):
    folder="extension/results/"
    metadata=json.loads(files[folder+"inference/manifest.json"])
    names=set(metadata["model_order"])
    require(names=={"gnn_identity","gnn_static_geo","gnn_dynamic_perm","gnn_absolute","gnn_signed",
                    "gnn_dynamic_obs","nograph_station_gru","mlp_dst_sw","persistence","ridge_dst_sw",
                    "obrien_mcpherron_2000"},"扩展模型集合")
    for name,n in EXT_CASES.items():
        data=files[name]
        require(hash_bytes(data)==metadata["cases"][PurePosixPath(name).stem]["file_sha256"],"扩展误差摘要")
        arrays=numeric_members(data)
        require(set(arrays)==names|{"graph","time"} and arrays["graph"][:2]==("<i8",(n,5)) and
                arrays["time"][:2]==("<M8[h]",(n,)) and
                all(arrays[k][:2]==("<f8",(3,n,3)) for k in names),"预报误差、时标和计数结构")
    expected=EXT_WEIGHTS|{k+".json" for k in EXT_NETS}|{"config.json"}
    with zipfile.ZipFile(io.BytesIO(files[EXT_PACK])) as z:
        require(set(z.namelist())==expected|{"SHA256SUMS"} and len(z.infolist())==45,"扩展参数包成员")
        hashes={line.split()[1]:line.split()[0] for line in z.read("SHA256SUMS").decode().splitlines()}
        require(set(hashes)==expected,"扩展参数清单")
        for name in sorted(expected):
            raw=z.read(name)
            require(hash_bytes(raw)==hashes[name],"扩展参数摘要")
            if name.endswith(".json"):
                inspect(raw,name)
                key=folder+("config.json" if name=="config.json" else "run_records/"+name.split("/")[-1])
                require(files[key]==raw,"参数包元数据不同")
            else:
                params=numeric_members(raw)
                count=588 if name=="weights/ridge.npz" else json.loads(z.read(name[:-4]+".json"))["num_params"]
                require(all(d in ("<f4","<f8") for d,_,_ in params.values())
                        and sum(n for _,_,n in params.values())==count,"扩展参数数目")
    prov=json.loads(files["extension/logs/provenance.json"])
    require(hash_bytes(files["model/final_test/predictions_test.csv.gz"])==prov["input_predictions"]
            and hash_bytes(files["extension/additional-plan.md"])==prov["plan_sha256"],"原预测或扩展方案摘要")


def check_weights(raw):
    # 独立校验交付的动态 GNN 参数包。只解析 NPY 头，不载入模型或反序列化对象。
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        seeds = {f"seed_{k}.npz" for k in (42,123,456)}
        require(set(z.namelist())==seeds|{"preprocessing.json","SHA256SUMS"}
                and len(z.infolist())==5,"意外的权重包结构")
        inspect(z.read("preprocessing.json"),"preprocessing.json")
        digests = {line.split()[1]:line.split()[0] for line in z.read("SHA256SUMS").decode().splitlines()}
        require(set(digests)==seeds|{"preprocessing.json"},"权重清单")
        for name,dg in digests.items():
            data=z.read(name)
            require(hash_bytes(data)==dg,"权重哈希")
            if name not in seeds:
                continue
            with zipfile.ZipFile(io.BytesIO(data)) as inner:
                count=0
                for n in inner.namelist():
                    require(re.fullmatch(r"[A-Za-z0-9_.]+\.npy",n),"参数名")
                    a=inner.read(n)
                    require(a[:6]==b"\x93NUMPY","权重格式")
                    j=10 if a[6]==1 else 12
                    end=j+int.from_bytes(a[8:j],"little")
                    hdr=ast.literal_eval(a[j:end].decode("ascii").strip())
                    require(hdr["descr"] in ("<f4",">f4"),"非数值参数")
                    length=1
                    for dim in hdr["shape"]:
                        length*=dim
                    require(len(a)-end==length*4,"参数长度")
                    count+=length
                require(count==91387,"模型参数量")


def edit_author(raw,is_patch):
    before,sep,diff = raw.partition(b"diff --git ") if is_patch else (raw,b"",b"")
    require(not is_patch or bool(sep),"补丁无正文")
    cleaned=re.sub(rb"(?m)^(?:Author|Committer|From|Signed-off-by):[^\r\n]*\r?\n",b"",before)
    return cleaned+sep+diff


def institution_ack(s):
    # 仅针对随包的 39 段 SuperMAG 机构鸣谢。保留特殊的多段机构名与初步数据声明。
    if not re.search(r"(?i)\bPI[s' :,]|\bDr\.",s):
        return s
    text,marker,notice=s.partition("*****")
    parts=re.sub(r"\s+"," ",text).strip().split(";")
    require(len(parts)==39 and "Intermagnet" in parts[0] and "SuperMAG" in parts[37],
            "SuperMAG 机构列表格式变化，请复核")
    answer=[]
    for i,item in enumerate(parts):
        keep = 2 if i in {3,9,16,18,30} else 1
        answer.append(",".join(item.strip().split(",")[:keep]))
    return ";\n".join(answer)+".\n"+(("\n"+marker+notice) if marker else "")


def wdc(raw,root):
    obj=json.loads(raw)
    with (root/"data/station_summary_qc.csv").open(encoding="utf-8",newline="") as f:
        attrs={r["code"]:r for r in csv.DictReader(f)}
    changed=False
    for code,station in obj["stations"].items():
        info=station["parse_info"]
        original=info.get("ack_text","")
        if not re.search(r"(?i)@|\bTel:|Dear Colleague",original):
            continue
        row=attrs[code]
        # 逐站机构与公开网址来自冻结汇总，data_usage_headers 保持原状。
        request="If these data are used in a publication kindly acknowledge:"
        text="\n".join(dict.fromkeys(x for x in (code+" "+station["name"],row["institutes"],
                     request if request in original else "",
                     row["acknowledgement"].replace("_x000D_","").strip(),*info["data_usage_headers"],
                     "WDC for Geomagnetism, Edinburgh","British Geological Survey") if x))
        for url in re.findall(r"https?://[^\s<>]+", original):
            if url not in text:
                text+="\n"+url
        if "appreciate a reprint" in original:
            text+="\nThe observatory contact person would highly appreciate a reprint."
        info["ack_text"]=text
        changed=True
    return encoded(obj) if changed else raw


def machine_label(root):
    labels=[p.name[:-len("_verify.log")] for p in (root/"short").glob("*_verify.log")
            if p.name not in ("local_verify.log","training_verify.log")]
    require(len(labels)<=1, "核对短窗机器标签")
    return labels[0] if labels else None


def clean(name,raw,root):
    if name in EXT_CASES or name in POLAR_CASES or name in SCENARIO_CASES or name==EXT_PACK:
        return raw
    if name in {"basdata/bas_source.json","basdata/geographic_metadata_source.json","basdata/omni_sources.json","aecheck/nasa_documents.json"}:
        obj=json.loads(raw)
        items=obj if isinstance(obj,list) else [obj]
        if any("local_mtime_utc" in r for r in items):
            for r in items:
                r.pop("local_mtime_utc",None)
            return encoded(obj)
        return raw
    if name=="aecheck/aecheck/frozen.json":
        obj=json.loads(raw)
        link="basdata/omni_sources.json"
        src=(root/link).read_bytes()
        require(hash_bytes(src)==obj["source_manifest_sha256"],"AE 来源与基准不一致")
        for item in obj["files"]:
            item.pop("local_mtime_utc",None)
        obj.setdefault("original_source_manifest_sha256",obj["source_manifest_sha256"])
        obj["source_manifest_sha256"]=hash_bytes(clean(link,src,root))
        return encoded(obj)
    if name.endswith(".patch") or name=="model/autoresearch/git_log.txt":
        return edit_author(raw,name.endswith(".patch"))
    if name=="data/wdc_audit.json":
        return wdc(raw,root)
    if name=="model/offline_dst.zip":
        check_weights(raw)
        return raw
    if name=="short/source.zip":
        return clean_code_zip(raw,root)
    if name.endswith(".zip"):
        raise ValueError(name+" 属于新增 ZIP，需确认成员类型再归档")
    if PurePosixPath(name).suffix not in TEXT:
        return raw
    if name.startswith("audit/"):
        return raw
    s=raw.decode("utf-8")
    if name=="aecheck/README.md":
        s=s.replace("其中 `local_mtime_utc` 是原清单中的文件时间","交付版移除本地文件时间并重算清单哈希，原清单指纹保存在 `original_source_manifest_sha256`")
    if name in {"short/SuperMAG.txt","pulse/supermag_acknowledgements.txt"}:
        s=institution_ack(s)
    if name=="short/README.md":
        s=s.replace("公开展示或投稿请保留[原头指定完整致谢](SuperMAG.txt)","本副本仅附[机构致谢](SuperMAG.txt)，公开展示或投稿请从原发布方取回完整致谢")
    if name=="pulse/README.md":
        s=s.replace("完整 SuperMAG 机构致谢","SuperMAG 机构致谢摘录")
    if name=="short/run_metadata.json":
        j=json.loads(s)
        j.pop("host",None)
        k="supermag_acknowledgment_clean"
        if k in j:
            j[k]=institution_ack(j[k])
        return encoded(j)
    if name=="short/run_provenance.json":
        j=json.loads(s)
        if machine_label(root) in j:
            j["training_environment"]=j.pop(machine_label(root))
            return encoded(j)
    if name=="short/training_run.log":
        s=re.sub(r"(?m)^Host: [^|\r\n]+\| *","",s)
    if name=="short/tools/release_tools.py" and machine_label(root):
        s=s.replace(machine_label(root)+"_verify.log","training_verify.log")
    if name=="model/README.md" and not any((root/"model/code").rglob("ERRATA.md")):
        s=s.replace("METHODS_FROZEN.md 和代码目录的 ERRATA.md","METHODS_FROZEN.md 开头的阅读说明与勘误")
    if name in {"data/README.md","physics/README.md","risk/README.md","substorm/README.md"}:
        if "../audit/REPRODUCE.md" not in s:
            s="> 交付版的文件位置和重建命令见 [受控复现实验清单](../audit/REPRODUCE.md)。请在新建工作区执行。\n\n"+s
    if name=="substorm/src/config.py":
        s=re.sub(r'(?m)^DEFAULT_WORK_ROOT *= *Path\(r?"[A-Za-z]:[^\r\n]+','DEFAULT_WORK_ROOT = Path(".")',s)
        s=re.sub(r'(?m)^DEFAULT_SOPHIE_PATH *= *Path\(r?"[A-Za-z]:[^\r\n]+',
                 'DEFAULT_SOPHIE_PATH = DEFAULT_WORK_ROOT / "raw_sophie" / "SOPHIEdataset.csv"',s)
        s=s.replace("Default remote Windows execution root (overridable via CLI / env)","Defaults relative to the working directory")
    if name=="substorm/src/tests/test_pipeline.py":
        s=re.sub(r"[a-zA-Z]:[^ \r\n]+?python\.exe","python",s)
    if name=="substorm/logs/pipeline_run.log":
        def command(m):
            cmd=m.group(0)
            file=re.search(r"\d\d_\w+\.py",cmd)
            if file:
                args="src/"+file.group()+" --work-root ."
                if file.group().startswith(("02_","05_")):
                    args+=" --sophie-path raw_sophie/SOPHIEdataset.csv"
            else:
                require("unittest" in cmd,"未知运行命令")
                args="-m unittest discover -s src/tests -v"
            return "===== RUN: python "+args+" ====="
        s=re.sub(r"(?m)^===== RUN: [A-Za-z]:[^\r\n]+",command,s)
    if name.endswith("pytest.log"):
        s=re.sub(r"(?m)^rootdir: [^\r\n]+","rootdir: .",s)
    if name=="pulse/scripts/analyze_pulse.py":
        s=re.sub(r'(?m)^DEFAULT_ZIP = Path\("/[^\r\n]+','DEFAULT_ZIP = PULSE_DIR / "main.zip"',s)
        s=re.sub(r'(?m)^DEFAULT_RAW_DIR = Path\("/[^\r\n]+','DEFAULT_RAW_DIR = PULSE_DIR / "pulse_raw"',s)
    if name=="pulse/README.md":
        s=re.sub(r"(--zip-path )/[^\s]+/main\.zip",r"\1main.zip",s)
    if name=="pulse/PULSE_ANALYSIS_REPORT.md":
        s=s.replace("并完整保存为","，仅保留机构署名，另存为")
    if name in {"data/DATA_AUDIT_REPORT.md","data/scripts/generate_report.py"}:
        if machine_label(root):
            s=s.replace(machine_label(root),"Windows")
        s=s.replace("ZIP 时的时间戳头","ZIP 时的中央目录平台标识")
    if name=="physics/code/scripts/run_physics.py" and machine_label(root):
        s=s.replace("remote "+machine_label(root)+" Anaconda","Anaconda")
    return s.encode()


def clean_code_zip(raw,root):
    out=io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as z,zipfile.ZipFile(out,"w") as target:
        for name in sorted(z.namelist()):
            p=safe(name)
            if name.endswith("/") or any(t.startswith(".") or t in SKIP for t in p.parts):
                continue
            require(p.suffix in TEXT,"源码包有未核对二进制")
            data=clean("short/"+name,z.read(name),root)
            inspect(data,"short/source.zip!"+name)
            info=zipfile.ZipInfo(name)
            info.create_system=3
            info.external_attr=0o100644<<16
            target.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    return out.getvalue()


def patch_test(files):
    """在内存逐行应用统一差异，禁止模糊匹配。基线和回退均用交付文件。"""
    prefix="model/code/exp_gnn_dst/"
    state={k:files[prefix+k] for k in ("src/config.py","src/models.py")}
    base=[k for k in files if "/patches/iter0_" in k]
    require(len(base)==1,"缺少基线配置")
    state["src/config.py"]=files[base[0]]
    records=[]
    for filename in sorted(k for k in files if "/patches/iter" in k and k.endswith(".patch")):
        patch=files[filename]
        blocks=patch.split(b"diff --git ")[1:]
        require(bool(blocks),"空补丁")
        for part in blocks:
            first=part.splitlines()[0].decode().split()
            target=first[0][2:]
            require(target in state and first==["a/"+target,"b/"+target],"不支持的补丁目标")
            src=state[target].splitlines(keepends=True)
            pos=0
            lines=[]
            hunks=re.split(rb"(?m)^@@ ",part)[1:]
            require(bool(hunks),"补丁缺少 hunk")
            for hunk in hunks:
                header,*body=hunk.splitlines(keepends=True)
                m=re.match(rb"-(\d+),(\d+) \+(\d+),(\d+) @@",header)
                require(m is not None,"补丁头")
                old,n,new,r=map(int,m.groups())
                lines.extend(src[pos:old-1])
                require(len(lines)==new-1,"补丁行号")
                left=[l[1:] for l in body if l.startswith((b"-",b" "))]
                right=[l[1:] for l in body if l.startswith((b"+",b" "))]
                require(len(left)==n and len(right)==r and src[old-1:old-1+n]==left,
                        "补丁上下文不符 "+filename)
                lines.extend(right)
                pos=old-1+n
            state[target]=b"".join(lines+src[pos:])
            compile(state[target],"patched","exec")
        records.append(PurePosixPath(filename).name)
    require(len(records)==10 and all(files[prefix+k]==s for k,s in state.items()),"补丁未恢复冻结源码")
    return records


def file_list(root):
    result={}
    for part in MODULES:
        folder=root/part
        require(not folder.is_symlink(),"模块目录不能为链接")
        if not folder.exists():
            require(part not in CORE,"缺少模块 "+part)
            continue
        for file in sorted(folder.rglob("*")):
            path=file.relative_to(root)
            if any(x.startswith(".") or x in SKIP for x in path.parts):
                continue
            require(not file.is_symlink(),"跳过链接前需人工确认")
            if not file.is_file() or path.as_posix() in OMIT:
                continue
            if part=="audit" and len(path.parts)!=2:
                continue
            if path.as_posix() not in EXT_CASES and path.as_posix() not in POLAR_CASES and path.as_posix() not in SCENARIO_CASES and file.suffix in {".pt",".pth",".npz",".npy",".pyc",".pkl",".pem",".key",".ckpt"}:
                continue
            if part=="audit" and file.suffix not in {".py",".log",".md",".csv"}:
                continue
            if file.name=="SHA256SUMS" or file.name=="checksums.json":
                continue
            require(file.suffix.lower() in TEXT|{".gz",".pdf",".png",".zip"} or
                    path.as_posix() in EXT_CASES or path.as_posix() in POLAR_CASES or path.as_posix() in SCENARIO_CASES,"新增文件类型需审查 "+str(path))
            key=path.as_posix()
            safe(key)
            result[key]=(file.stat().st_size,file.stat().st_mtime_ns)
    return result


def build(root):
    listing=file_list(root)
    require(all(any(key.startswith(m+"/") for key in listing) for m in MODULES),"固定模块未齐")
    files={}
    changed=[]
    for name in listing:
        orig=(root/name).read_bytes()
        data=clean(name,orig,root)
        if name.endswith(".patch"):
            require(orig.split(b"diff --git ",1)[1]==data.split(b"diff --git ",1)[1],"补丁正文变化")
        if data!=orig:
            changed.append(name)
            if name.endswith(".md"):
                links=rb"\]\(([^\s)]+)\)|https?://[^\s)<>]+"
                before={x[0] for x in re.finditer(links,orig)}
                after={x[0] for x in re.finditer(links,data)}
                require(before<=after,name+" 的文档链接变动")
        if name.startswith("short/") and machine_label(root) and name=="short/"+machine_label(root)+"_verify.log":
            name="short/training_verify.log"
            changed.append(name)
        require(name not in files,"同名交付文件 "+name)
        files[name]=data
    require(listing==file_list(root),"组包中途输入变化，请在原模块导出完成后重跑")
    extra="replication/src/frozen/additional.py"
    if "replication/README.md" in files and extra not in files:
        for f in ("summary.py","network.py","catalog.py","check_results.py","test_network.py"):
            require(files["replication/src/frozen/"+f]==files["polar5/src/"+f],"发现期冻结源码不符")
        files[extra]=files["polar5/src/additional.py"]
        changed.append(extra)
    for module in MODULES:
        prefix=module+"/"
        subset={k[len(prefix):]:v for k,v in files.items() if k.startswith(prefix)}
        if not subset:
            continue
        if module=="model" or (root/module/"checksums.json").is_file():
            subset["checksums.json"]=encoded(checksum_table(module,subset))
            files[prefix+"checksums.json"]=subset["checksums.json"]
        if module!="audit" and (module in {"short","lead","jumps","window","phase","state","state2","data","risk","physics","substorm","pulse"} or (root/module/"SHA256SUMS").is_file()):
            files[prefix+"SHA256SUMS"]=manifest(subset)
    replayed=patch_test(files)
    additions=[s for s in MODULES if any(k.startswith(s+"/") for k in files)]
    notes=[
        "# 离线交付副本", "",
        "主实验单查可从本目录执行 `python audit/check.py`。环境、取数及重建命令见 [审计说明](audit/README.md) 和 [复现清单](audit/REPRODUCE.md)。",
        "运行 `python audit/package.py --verify` 核对根清单、补丁和参数包。使用 `python audit/package.py --output ../fresh-evidence` 生成另一新副本。", "",
        "## 内容及变更", "",
        "完整核验请运行 `python -X utf8 -B audit/verify_all.py`。分包和复验说明见 [BUNDLE.md](audit/BUNDLE.md)。分期复验使用与发现期相同的冻结源码，缺少的 additional.py 由 polar5/src 补齐。原资料链接及摘要保留，移除 BAS 下载机器的本地文件时间。",
        "极区两个 NPZ 仅附误差、矩、索引、触发标志、图计数和固定模型/种子标签。AE 来源清单按去本地时间版重做，原下载文件指纹与极区输入哈希均保留。",
        "扩展包保留精确核验所需的三份纯数值推理误差、时标和图计数，以及 21 份神经网络参数和岭系数。数据使用条件仍适用于推导量。未收录台站原始序列、NetCDF、原始事件目录及训练缓存。",
        "延迟、无历史和常规对照仅附预报误差、时标、门控、事件、矩和来源指纹等派生量。读出表包含编号站掩码及聚合权重，ABG 敏感性复核附预测差和掩码摘要，不含原始台站观测。分层、统一转阳与早报机会排序见 [增补核验](audit/ADDITIONS.md)。",
        "已收录 " + "、".join(additions) + "。各组原始计算与观测数据的来源摘要未重写。SHA256SUMS 覆盖除自身外的全部交付文件，目录内衍生清单按当前内容重建。原日志中记录的输入、训练时文件或旧版图件哈希是历史记录。",
        "排除系统伴生文件、隐藏配置、原料目录、已解包的亚暴、相移重复压缩包及对应校验文件。必要时将工作目录和临时路径改成可移植参数，去除邮件头中的作者、私人联系方式及机器标识。不会重写补丁差异正文。",
        "保留台站机构、发布方网址、论文作者与引用、协议和初步数据提示。机构致谢为去个人信息版本。重新使用数据时请按发布方规则核对完整署名。短窗源码包中的同名副本同步处理。",
        "离线动态图 ZIP 仅保留声明的三组数值参数、预处理信息及清单。已核验各组 91,387 个浮点参数。对补丁逐行验证全部上下文，已应用 "+str(len(replayed))+" 个补丁，含 4 次回退，最终配置和模型源码与冻结版逐字节相同。",
        "交付说明补充了重建入口与模型勘误位置。短窗机器核验日志采用通用文件名。共享数据的两个容器哈希差异已用 ZIP 平台标识复现。具体见审计说明。",
        "本工具只做结构和已知文本模式检查，不提供通用隐私保证。新增模块仍需人工审核，尤其是图件、说明和新文件类型。", "",
        "## 相对输入发生内容变化的文件", "",
        "下列清单不含新生成的索引、核验记录和本说明。", "",
        *["- `"+n+"`" for n in changed],
    ]
    if not changed:
        notes.append("本次输入已完成净化。")
    files["PACKAGE.md"]=("\n".join(notes)+"\n").encode()
    files["audit/packcheck.log"]=("打包阶段文本模式与清单检查，执行 python audit/packcheck.py 可重新扫描。\n"
        "补丁在内存严格重放并回到冻结版本，未用 Git 仓库。\n"+"\n".join(replayed)+"\n").encode()
    files["audit/SHA256SUMS"]=manifest({k[6:]:v for k,v in files.items() if k.startswith("audit/")})
    validate(files)
    return files


def validate(files):
    require(all(any(key.startswith(m+"/") for key in files) for m in MODULES),"固定模块未齐")
    for k,b in files.items():
        safe(k)
        if k.endswith(".md"):
            import posixpath
            for dest in re.findall(r"\]\(([^\s)]+)\)",b.decode("utf-8")):
                if ":" not in dest and not dest.startswith("#"):
                    rel=posixpath.normpath(posixpath.join(posixpath.dirname(k),dest.split("#")[0]))
                    if rel=="extdata/README.md" and not any(t.startswith("extdata/") for t in files):
                        continue
                    require(rel in files or any(t.startswith(rel+"/") for t in files),k+" 的相对链接缺少目标 "+rel)
        if PurePosixPath(k).suffix in TEXT:
            inspect(b,k)
        elif k.endswith((".pdf",".png",".gz")):
            inspect_binary(b,k)
        if k=="model/offline_dst.zip":
            check_weights(b)
        if k=="short/source.zip":
            with zipfile.ZipFile(io.BytesIO(b)) as z:
                for n in z.namelist():
                    safe(n)
                    inspect(z.read(n),k+"!"+n)
                    if "short/"+n in files:
                        require(z.read(n)==files["short/"+n],"短窗压缩包副本不符 "+n)
    patch_test(files)
    if EXT_PACK in files:
        extension_assets(files)
    polar_assets(files)
    scenario_assets(files)
    abg=list(csv.DictReader(io.StringIO(files["audit/abg_checksums.csv"].decode())))
    require(len(abg)==len({r["filename"] for r in abg})==11,"ABG 清单")
    for row in abg:
        require(hash_bytes(files["audit/"+row["filename"]])==row["sha256"],"ABG 衍生物摘要")
    for key,dg in json.loads(files["opportunity/provenance.json"])["source_sha256"].items():
        require(hash_bytes(files[key])==dg,"排序输入摘要 "+key)
    for branch in ("state","state2"):
        if branch+"/manifest.json" in files:
            for name,dg in json.loads(files[branch+"/manifest.json"])["sha256"].items():
                rel=name[3:] if name.startswith("../") else branch+"/"+name
                require(hash_bytes(files[rel])==dg,"分层输入、输出或代码摘要不符 "+rel)
    if "phase/manifest.json" in files:
        phase=json.loads(files["phase/manifest.json"])
        for f,digest in phase["output_sha256"].items():
            require(hash_bytes(files["phase/"+f])==digest,"相移表摘要")
        for f,digest in phase["source_sha256"].items():
            if f.startswith("evidence/"):
                require(hash_bytes(files[f[9:]])==digest,"相移输入摘要")
    if "window/manifest.json" in files:
        win=json.loads(files["window/manifest.json"])
        for section,prefix in [("output_sha256","window/"),("evidence_sha256","")]:
            for item,digest in win[section].items():
                require(hash_bytes(files[prefix+item])==digest,"滑窗清单与实际输入输出不符 "+item)
    if "jumps/manifest.json" in files:
        m=json.loads(files["jumps/manifest.json"])
        for section,prefix in [("csv_sha256","jumps/"),("physics_sha256","physics/")]:
            for item,digest in m[section].items():
                require(hash_bytes(files[prefix+item])==digest,"跃变表或特征摘要不符 "+item)
    for module in MODULES:
        prefix=module+"/"
        subset={k[len(prefix):]:v for k,v in files.items() if k.startswith(prefix)}
        if "SHA256SUMS" in subset:
            require(subset.pop("SHA256SUMS")==manifest(subset),"模块校验 "+module)
        if "checksums.json" in subset:
            check=json.loads(subset.pop("checksums.json"))
            require(check==checksum_table(module,subset),"模块校验 "+module)


def verify(root):
    listing={}
    for f in sorted(root.rglob("*")):
        name=f.relative_to(root).as_posix()
        require(not f.is_symlink(),"交付副本出现链接")
        if f.is_file() and name!="SHA256SUMS":
            listing[name]=f.read_bytes()
    require(manifest(listing)==(root/"SHA256SUMS").read_bytes(),"根 SHA256SUMS 与目录内容不符")
    validate(listing)
    print("PASS",len(listing),"个文件及清单，10 个搜索补丁含 4 次回退，3 组主模型参数",
          "及扩展参数、3 份推理误差档" if EXT_PACK in listing else "")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[1])
    p=ap.add_mutually_exclusive_group(required=True)
    p.add_argument("--output",type=Path,help="新的目标目录，拒绝覆盖")
    p.add_argument("--verify",action="store_true",help="复查当前副本（或 --source 指定的副本）")
    p.add_argument("--plan",action="store_true",help="在内存验证变换，不写文件")
    a=ap.parse_args()
    src=a.source.resolve()
    if a.verify:
        verify(src)
        return
    files=build(src)
    if a.plan:
        print("PASS 组包预检",len(files),"文件")
        return
    dst=a.output.resolve()
    require(not dst.exists() and src not in dst.parents,"目标目录需全新且位于来源目录之外")
    dst.mkdir(parents=True,exist_ok=False)
    for name,b in sorted(files.items()):
        f=dst/name
        f.parent.mkdir(exist_ok=True,parents=True)
        with f.open("xb") as out:
            out.write(b)
    (dst/"SHA256SUMS").write_bytes(manifest(files))
    del files
    verify(dst)


if __name__=="__main__":
    main()
