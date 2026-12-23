#!/bin/zsh
# Build in an unpacked local copy. Each run uses a new, named revision.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
revision="${1:-review}"
[[ "$revision" =~ ^[a-z0-9][a-z0-9_-]*$ ]] || {
  print -u2 "版本名须以小写英文字母或数字开头，只能含小写英文字母、数字、连字符和下划线。"
  exit 2
}
dest="out/$revision"
[[ ! -e "$dest" && ! -e "checked/$revision.pptx" && ! -e "build/$revision" && ! -e "build/$revision.json" ]] || {
  print -u2 "版本 $revision 已存在，请另取版本名。"
  exit 2
}
zsh bootstrap.sh
export CODEX_MEMORY_CLASS=heavy
"$RUNTIME_NODE" layout.mjs "$revision"
zsh render.sh "$revision"
"$RUNTIME_PYTHON" verify.py "$revision"
"$RUNTIME_NODE" edit-test.mjs "$revision"
mkdir -p "$dest"
cp "checked/$revision.pptx" "$dest/slides.pptx"
cp "build/$revision/$revision.pdf" "$dest/slides.pdf"
cp "build/$revision.md" "$dest/讲解稿.md"
print "已生成 $dest，逐页检查图见 build/$revision。"
