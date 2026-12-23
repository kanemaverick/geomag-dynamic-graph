#!/bin/zsh
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
source fonts.sh
revision="$1"
target="$PWD/build/$revision"
mkdir -p "$target"
profile="$("$RUNTIME_PYTHON" -c 'from pathlib import Path; print(Path("build/lo-ping").resolve().as_uri())')"
"$RUNTIME_BIN_DIR/soffice" "-env:UserInstallation=$profile" --headless --nologo --norestore --convert-to 'pdf:impress_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},"ReduceImageResolution":{"type":"boolean","value":"false"}}' --outdir "$target" "checked/$revision.pptx"
pdfinfo "$target/$revision.pdf" | grep -E "(Pages|Page size|File size)"
pdftoppm -scale-to 1280 -png "$target/$revision.pdf" "$target/p"
