#!/bin/zsh
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
for required in "$RUNTIME_NODE" "$RUNTIME_PYTHON" "$RUNTIME_BIN_DIR/soffice" \
  "$SKILL_DIR/container_tools/artifact_tool_utils.mjs" "$SKILL_DIR/container_tools/native_layout_slots.mjs" \
  "$RUNTIME_NODE_MODULES/@oai/artifact-tool/package.json" "$RUNTIME_NODE_MODULES/sharp/package.json"; do
  [[ -f "$required" ]] || { print -u2 "缺少 $required，请检查 RUNTIME_DIR 和 SKILL_DIR"; exit 1; }
done
for prog in fc-match pdfinfo pdftoppm; do
  command -v "$prog" >/dev/null || { print -u2 "未找到 $prog"; exit 1; }
done
[[ "$(env -u FONTCONFIG_FILE fc-match -f '%{family}' 'PingFang SC')" == *'PingFang SC'* ]] || {
  print -u2 "当前环境缺少苹方简体 PingFang SC。请使用具备此字体的环境。"
  exit 1
}
mkdir -p build/fontcache checked
if [[ ! -e node_modules && ! -L node_modules ]]; then
  ln -s "$RUNTIME_NODE_MODULES" node_modules
fi
for module in common.mjs content.mjs layout.mjs edit-test.mjs; do
  "$RUNTIME_NODE" --check "$module"
done
