# 地磁台站动态耦合与磁暴短时预警

本包用于离线重建 13 页课堂课件、同版 PDF 和逐页讲解稿。10 张 PNG 均为本研究的科学插图，封面和第 8 页取自同一幅图的不同面板。包内没有原始观测、模型权重、字体或软件依赖。

## 本地重建

在 macOS 上把本包解压到独立、可写的目录，在含本说明文件的目录运行下列命令。

```sh
CODEX_MEMORY_CLASS=heavy zsh rebuild.sh review
```

生成文件在 `out/review/`，逐页预览在 `build/review/`，核验结果在 `build/review.validation.json`。脚本只使用本地安装，按顺序运行各步骤，自动建立指向运行时的 `node_modules` 软链接。再次运行时请换用版本名，如 `review2`，以免覆盖已有成果。

## 运行环境

- 使用 zsh 和本地 Codex 主运行时。本版使用 Node.js 24.24.0、@oai/artifact-tool 2.8.268、sharp 0.35.6、Python 3.12.16 及 lxml、Pillow、pdfplumber。
- 使用 Presentations 26.1221.11919 的 `container_tools` 目录，包括版式、演讲备注和成品检查工具。PDF 由运行时的 LibreOffice 无界面导出，逐页预览使用 Poppler 的 pdfinfo 和 pdftoppm。
- 中文使用系统苹方简体 PingFang SC。需要可运行的 fontconfig 命令 fc-match。请在放映电脑上核对该字体，避免自动替换造成换行。
- `env.sh` 默认从当前用户的标准安装位置取依赖。若安装目录不同，请在运行前设置环境变量 `RUNTIME_DIR` 指向含 node、python、bin 的 dependencies 目录，`SKILL_DIR` 指向含 container_tools 的 presentations 技能目录。

## 编辑与核验

- `content.mjs` 集中保存逐页标题、副题、讲解、时长、脚注与出处。讲解稿和讲者备注共用同一份讲解文字。
- `layout.mjs` 按页编排正文、原生表格和插图。`common.mjs` 负责字体、配色、母版、图片裁切、导出和校验。图像裁切参数顺序为左、上、宽、高，单位为原始像素。版面坐标按 1280 × 720 计算，字号用磅。
- 第 3 页的两个图例须分别维护。全球图按测试期三分量同时有效的小时占比分为至少 90%、大于零且低于 90% 和零。极区图另以 50% 分档，50% 归入中间组。空心圆在全球图表示无数据，在极区图表示至少 50% 且低于 90%。极区无观测用灰叉表示。详见主文图 1、图 11。
- 第 12 页按主文第 11.4、11.5 节、图 21、表 14 及补充材料 S9.5、S9.8 编辑。表中三组均用预测转阳规则，发报、命中、虚警和早报取自表 S9.8a 中 −50 nT 的实测动态图行。平均 RMSE 差与配对区间取自表 S9.8b，保留三位小数。请勿用表 5 的 24 小时合并次数替换。第 13 页沿用两项主检验各自的规则。
- `bootstrap.sh` 检查依赖，`fonts.sh` 和 `render.sh` 负责字体配置与渲染。`verify.py` 核对页数、文字、原图像素、时间口径、表格和关键数值。`edit-test.mjs` 在副本中试改表格与共用版式。变更研究内容时，请按新资料同步维护对应的检查条件，并逐页查看渲染图。
- 本包供本地课程研究使用。图源和数据提供者见各页脚注、备注与讲解稿，完整致谢见配套补充材料 S10–11。感谢 WDC Edinburgh、INTERMAGNET、京都 WDC、NASA OMNI2、SuperMAG 及协作台网、BAS 极地数据中心和 SOPHIE 目录作者。底图来自 Natural Earth。SOPHIE 目录衍生统计沿用 CC BY-NC-SA 4.0。Contains public sector information licensed under the Open Government Licence v3.0.
