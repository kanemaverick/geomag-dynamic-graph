#!/usr/bin/env python3
"""Package publishable results, standalone runnable source code, dependencies, frozen logs,
and SHA256 verification manifest to ../../../evidence/model/ while strictly excluding raw
station sequences, secrets, local absolute paths, and virtual environments."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = EXP_ROOT.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_tree_clean(src: Path, dst: Path) -> int:
    count = 0
    if not src.exists():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.rglob("*"):
        if item.is_file():
            if any(part in ("__pycache__", ".pytest_cache", ".git", ".venv") for part in item.parts):
                continue
            if item.suffix in (".npz", ".pt", ".pth", ".h5", ".pyc"):
                continue
            rel = item.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Export clean model evidence package to ../../../evidence/model")
    parser.add_argument("--src-final", type=str, default="outputs/final_test")
    parser.add_argument("--src-autoresearch", type=str, default="autoresearch")
    parser.add_argument("--dst", type=str, default="../../../evidence/model")
    args = parser.parse_args()

    dst_root = (EXP_ROOT / args.dst).resolve()
    dst_root.mkdir(parents=True, exist_ok=True)

    # 1. Test results, tables, figures, metadata
    n_final = copy_tree_clean(EXP_ROOT / args.src_final, dst_root / "final_test")

    # 1b. Optional exploratory post-hoc interpretation outputs
    n_interp = copy_tree_clean(EXP_ROOT / "outputs/interpretation", dst_root / "interpretation")

    # 2. AutoResearch logs (results.tsv, handoff.json, evals-summary.md, qc_val_comparison.json)
    n_ar = copy_tree_clean(EXP_ROOT / args.src_autoresearch, dst_root / "autoresearch")

    # 3. Standalone runnable source package + dependencies (no .venv, no raw data)
    code_dst = dst_root / "code"
    n_code = 0
    for sub in ("src", "scripts", "tests"):
        n_code += copy_tree_clean(EXP_ROOT / sub, code_dst / "exp_gnn_dst" / sub)
    for dep in ("pyproject.toml", "uv.lock"):
        p = MODEL_ROOT / dep
        if p.exists():
            (code_dst / dep).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, code_dst / dep)
            n_code += 1

    # 4. Module docs
    n_docs = 0
    for name in ("README.md", "METHODS_FROZEN.md", "RESULTS.md"):
        p = MODEL_ROOT / name
        if p.exists():
            shutil.copy2(p, dst_root / name)
            n_docs += 1

    # 5. Local experiment git log snapshot (relative, no local paths)
    git_log = subprocess.run(
        ["git", "-C", str(EXP_ROOT), "log", "--stat", "--decorate", "-n", "30"],
        capture_output=True,
        text=True,
        check=False,
    )
    if git_log.returncode == 0:
        (dst_root / "autoresearch" / "git_log.txt").parent.mkdir(parents=True, exist_ok=True)
        (dst_root / "autoresearch" / "git_log.txt").write_text(git_log.stdout, encoding="utf-8")

    # 6. Build SHA256 verification manifest for all exported artifacts (strictly relative paths)
    manifest = {}
    for item in sorted(dst_root.rglob("*")):
        if item.is_file() and item.name != "checksums.json":
            rel = item.relative_to(dst_root).as_posix()
            manifest[rel] = {"bytes": item.stat().st_size, "sha256": _sha256(item)}
    (dst_root / "checksums.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Exported {n_final} final_test, {n_interp} interpretation, {n_ar} autoresearch, {n_code} code/dep, {n_docs} docs "
        f"(total {len(manifest)} checksummed files) -> evidence/model/"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
