"""Pack an explicit derived-only allowlist from the experiment machine."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as fp:
        for data in iter(lambda:fp.read(2**20),b""):
            h.update(data)
    return h.hexdigest()


def collect():
    outputs=Path("outputs")
    dest=outputs/"derived.zip"
    with ZipFile(dest,"w") as z:
        for target in ("dst","ae"):
            for suffix in ("audit.json","config.json","elapsed.jsonl","frozen.json","evidence.npz"):
                p=outputs/f"{target}_{suffix}"
                if suffix=="evidence.npz":
                    assert digest(p)==json.loads((outputs/f"{target}_audit.json").read_text())["sha256"]
                z.write(p,p.as_posix(),compress_type=ZIP_STORED if suffix.endswith(".npz") else ZIP_DEFLATED)
        log=Path("predict.log")
        lines=log.read_text(encoding="utf-8").splitlines()
        assert len([r for r in lines if "HELD_OUT_FINISHED" in r])==2
        assert not any("Traceback" in r or ":\\" in r or ("/"+"Users/") in r for r in lines)
        z.write(log,"outputs/predict.log",compress_type=ZIP_DEFLATED)
    print("DERIVED_SHA256",digest(dest),dest.stat().st_size,flush=True)


if __name__=="__main__":
    collect()
