# 地磁课程论文的 Word 导出工具

这套脚本适用于随附课程论文的 Typst 模板，仅转换 `paper.typ`。解压配套的“终稿源材料.zip”后，可直接使用其中的 `review` 文件夹，已附矢量插图。导出时只读取主稿的实际依赖，不会改写原文、安装软件、联网或运行实验。

## 准备环境

在 macOS 上使用已经配置的 Codex 主运行时和 documents 技能。在同一环境中测试过 Python 3.12.16、Typst 0.15.1、Poppler 26.11.0。压缩包只含脚本、说明和校验清单。运行时、第三方库和字体均由接收端提供。

- `CODEX_DEPENDENCIES` 指向捆绑运行时的 dependencies 文件夹，内有 python/bin/python 以及 bin/override 下的 soffice、pdfinfo 和 pdftoppm。使用捆绑的无界面 LibreOffice。
- 捆绑 Python 中的库包括 python-docx 1.2.0、lxml 6.1.1、Pillow 13.0.0、pypdf 6.21.4、pypdfium2 5.13.0、pdf2image 1.17.0。
- `DOCUMENTS_SKILL` 指向含 render_docx.py 及 scripts/footnotes_report.py 的 documents 技能目录。Typst 命令须在 PATH 中可用。
- 本机使用 Songti SC、PingFang SC、Hiragino Sans GB、Helvetica Neue、STIX Two Text 和 STIX Two Math。默认自动查找系统字体。若字体保存在其他位置，可将 `GEOMAG_FONT_DIR` 指向包含所需字体的可读文件夹，供渲染进程使用。Typst 需能单独找到其字体。
- `GEOMAG_REVIEW` 指向含 paper.typ 的目录，`GEOMAG_WORD` 指向独立输出目录。保留脚本所在目录的写权限，以创建 .check 缓存。批量导出设置 `CODEX_MEMORY_CLASS=heavy`，请勿关闭 Python 断言。

## 在解压目录操作

假定 `word-source` 和 `终稿源材料` 是同级文件夹。先进入 `word-source`，执行以下命令。若运行时位置不同，请用实际路径配置相应变量。

```sh
shasum -a 256 -c SHA256SUMS
export CODEX_DEPENDENCIES="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies"
export DOCUMENTS_SKILL="$HOME/.codex/plugins/cache/openai-primary-runtime/documents/26.1221.11919/skills/documents"
export GEOMAG_REVIEW="$PWD/../终稿源材料/review"
export GEOMAG_WORD="$PWD/../Word导出"
PYTHON="$CODEX_DEPENDENCIES/python/bin/python"
CODEX_MEMORY_CLASS=heavy "$PYTHON" export.py
"$PYTHON" export.py --check-only
```

在 Word导出 中打开 paper.docx，点击首页作者栏填写署名。可在 Word 的“审阅”中加批注。文档和 validation.md 仅在成功完成各项自动校验后写出。程序会拒绝覆盖手动修改或来源不明的同名文件。要保留历史版本或已有批注，请更换 GEOMAG_WORD 指向的新目录。

在 100% 显示比例检查 .check/render 下的全部 page-*.png，尤其是中文换行、表头、图注、公式和页末。若有续页，检查该页前后的排版。完成后用实际复核文字替换双引号内容，再运行以下命令。此操作会校验预览与 Word 稿的哈希，仅更新 validation.md。

```sh
"$PYTHON" export.py --reviewed "实际检查结果"
```

## 工作原理和限制

export.py 串联导出和核对。source.py 先用 Typst 编译器跟踪依赖，在临时副本注入 metadata.typ，读取求值后的结构。writer.py、layout.py 与 omml.py 依次处理可编辑内容、版式和数学公式。audit.py 从保存后的文件回读文字、数值、单元格、公式、图片尺寸和链接，并核对渲染页首与页码。.check/run.json 记录本次输入摘要，.check/owned.json 用于识别已有输出。清除缓存后请使用新的输出目录。

图内文字保留在约 300 dpi 的 PNG 中，图注可单独编辑。源图、表、章节和文献编号按当前源码写入，手工增删内容不会自动重编号。文内引文数字和已识别的主稿交叉引用通过书签跳转，补充材料中的 S 系列编号保留为文字。外链核对的是目标地址和显示文字，未联网验证页面。本轮论文没有实际脚注，未用真实脚注验证分页。

本工具配合当前模板使用。新增 Typst 元素、表格定位方式或公式算子时可能需要适配。已在同一台 macOS 设备用捆绑 LibreOffice 渲染并核对，未在 Microsoft Word 桌面版及其他系统实测。字体差异可能改变换行和分页。科学数据和实验结论应另行复核。
