# 文档与核验记录（docs/）

本目录收录原始交付包中的阅读指南、复核记录、数据审计与打包审计文档，以及各模块 README / RESULTS 的汇总副本。所有文档为原始交付时的中文记录，正文中的路径按**原始交付目录**书写；下表给出在本仓库中的对应位置。

## 1. 文档索引

| 文件 | 内容 | 说明 |
|---|---|---|
| [00_先读.md](00_先读.md) | 交付阅读顺序、三个关键判断、数据使用边界 | 原始交付的入口文档（链接已适配本仓库路径） |
| [选题审阅与查表指南.md](选题审阅与查表指南.md) | 逐项对应原设想，列出可核对的表、图源与易混统计口径 | 查表入口 |
| [课堂复核说明.md](课堂复核说明.md) | `quicklab` 的预期读数与操作步骤 | 配套 `quicklab/` |
| [复核记录.md](复核记录.md) | 复核范围、31 项离线检查、5 个发布时刻的物理截断、版面与投影核验 | 核验总览 |
| [Word核验记录.md](Word核验记录.md) | Word 导出的表、公式、插图、参考文献与渲染核对 | 配套 `paper/word-source/` |
| [课件核验记录.md](课件核验记录.md) | 13 页课件、讲者备注、原生表与插图核对 | 配套 `slides/source/` |
| [附件离线复算.log](附件离线复算.log) | `audit/verify_all.py` 31 项离线检查的完整输出 | 需完整 `evidence/` 目录 |
| [DATA_AUDIT_REPORT.md](DATA_AUDIT_REPORT.md) | 68 站 + OMNI2 小时数据集审计与有效性报告 | 配套 `src/data/` 与 `data/README.md` |
| [DELIVERY.txt](DELIVERY.txt) | 离线证据包的分包、合并、校验与复算说明 | 含完整包/分包字节数与 SHA-256 |
| [SHA256SUMS.txt](SHA256SUMS.txt) | 原始交付目录 31 个文件的 SHA-256 清单 | 路径为原始交付路径 |
| [源文件说明.md](源文件说明.md) | 排版、插图与演示文件的使用方法 | 对应 `paper/*-source/`、`figures/`、`slides/source/`、`interactive/source/` |
| [release-check/](release-check/) | 截止时刻复验：`CHECK.md`、`check.csv`、`check.py`、`check.sh` | 脚本按原项目布局引用 `distribution/release-26/evidence-full.zip` 与 `study/data/hourly_qc.npz`，公开仓库不含这两份大文件 |
| [module-reports/](module-reports/) | 各模块 `README.md` / `RESULTS*.md` 的副本（63 份） | 与 `src/<module>/` 内文档同源 |

## 2. 原始交付路径 → 本仓库路径

| 原始交付 | 本仓库 |
|---|---|
| `00_先读.md` | `docs/00_先读.md` |
| `01_论文/01_*.pdf`、`02_补充材料.pdf`、`03_两页摘要.pdf` | `paper/pdf/` |
| `01_论文/04_*.docx` | `paper/docx/` |
| `02_答辩/01_课堂汇报.pptx`、`02_课堂汇报.pdf`、`03_逐页讲解.md` | `slides/` |
| `02_答辩/04_答辩备忘.pdf` | 未收录（20 问答备忘，保留在离线交付包中） |
| `02_答辩/05_磁暴交互图.html` | `interactive/05_磁暴交互图.html` |
| `03_实验复算/quicklab.zip` | `quicklab/`（未含 `forecast.npz`，见 `quicklab/PUBLIC_RELEASE_NOTE.md`） |
| `03_实验复算/课堂复核说明.md`、`选题审阅与查表指南.md` | `docs/` |
| `04_源文件/终稿源材料.zip` | `paper/typst-source/` |
| `04_源文件/word-source.zip` | `paper/word-source/` |
| `04_源文件/references.zip` | `paper/references/` |
| `04_源文件/slides-source.zip` | `slides/source/` |
| `04_源文件/科学插图.zip` | `figures/` |
| `04_源文件/storm-source.zip` | `interactive/source/` |
| `04_源文件/说明.md` | `docs/源文件说明.md` |
| `05_核验/复核记录.md`、`Word核验记录.md`、`课件核验记录.md`、`附件离线复算.log` | `docs/` |
| `05_核验/截止时刻复验/{CHECK.md,check.csv,check.py,check.sh}` | `docs/release-check/` |
| `evidence/`（26 模块、929 文件） | `src/`（代码与汇总表；原始观测、逐时大表、权重与压缩包不收录） |
| `evidence/data/DATA_AUDIT_REPORT.md` | `docs/DATA_AUDIT_REPORT.md` |
| `DELIVERY.txt`、`SHA256SUMS.txt` | `docs/` |

## 3. 离线复现包（不随仓库分发）

完整证据包 `evidence-full.zip` 为 170,342,860 字节，SHA-256 `dacea15fbd8c0686c6e5485496f48dee0b72801779112aaa3199feb79e241f91`；四个分包 `evidence-part-01~04.zip` 各小于 45 MB，解压合并后为 26 个模块、929 个文件、196,133,694 字节。合并、校验与离线复算命令见 [DELIVERY.txt](DELIVERY.txt)。在解出的 `evidence/` 目录中运行 `python -X utf8 -B audit/verify_all.py` 可复现 [附件离线复算.log](附件离线复算.log) 的 31 项检查。

## 4. 校验与隐私说明

- 仓库内所有文本文件已扫描，不含本机绝对路径、会话 ID、密钥或令牌；原始交付中的本机路径仅出现在未收录的打包日志中。
- 论文与课件署名栏保持留空（见 `CONTRIBUTING.md`）。
- `SHA256SUMS.txt`、各模块 `SHA256SUMS` / `checksums.json` 记录的是原始交付/离线包文件的指纹，与本公开精简版的目录内容不完全一致，属于预期差异。
