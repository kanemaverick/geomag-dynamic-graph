"""Optional data-free reference check. Retrieve only named public documentation.
Run from a separate output directory with curl and pdftotext available.
"""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

BASE="https://wdc.kugi.kyoto-u.ac.jp"
PAGES=["/wdc/Sec3.html","/wdc/pdf/AEDst_version_def_v4.pdf",
       "/aeasy/index.html","/aeasy/index-j.html","/hapi/","/hapi/formats",
       "/wdc/pdf/AEDst_version_def_v3.pdf","/wdc/pdf/AEDst_version_def_v2.pdf",
       "/wdc/pdf/AEDst_version_def_v5.pdf"]


def fetch(link):
    proc=subprocess.run(["curl","--silent","--show-error","--proto","=https","--limit-rate","450K",
                        "--max-filesize","3000000","--connect-timeout","15","--max-time","40",
                        "--write-out","%{response_code}",link],capture_output=True,check=True)
    body=proc.stdout[:-3]
    status=int(proc.stdout[-3:])
    result=dict(url=link,utc=datetime.now(timezone.utc).isoformat(),status=status)
    if status==404:
        return result
    if status!=200 or any(word in body.lower() for word in (b"captcha",b"challenge-platform",b"access denied")):
        raise ValueError(f"stop at {link}, HTTP {status}")
    result.update(bytes=len(body),sha256=hashlib.sha256(body).hexdigest())
    if link.endswith(".pdf"):
        if not body.startswith(b"%PDF"):
            raise ValueError("stop unexpected PDF response")
        page=subprocess.run(["pdftotext","-f","1","-l","1","-","-"],input=body,
                            capture_output=True,check=True).stdout.decode()
        plain=" ".join(page.split())
        print(link,plain[:160])
        print([plain[i-80:i+90] for i in [plain.find("1990")] if i>=80])
        result["p1_mentions_1990"]=("1990" in plain)
        result["p1_mentions_not_available"]=("not available" in plain)
    elif link.endswith("Sec3.html"):
        result["linked_definitions"]=sorted(set(x.decode() for x in
            re.findall(rb"AEDst_version_def_v[0-9]+\.pdf",body)))
    return result


def main():
    items=[]
    for p in PAGES:
        if items:
            time.sleep(4)
        result=fetch(BASE+p)
        items.append(result)
        print(result,flush=True)
        Path("document_sources.json").write_text(json.dumps(items,indent=2)+"\n")


if __name__=="__main__":
    main()
