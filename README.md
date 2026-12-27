# 地磁台站动态耦合与磁暴短时预警

**Dynamic Coupling of Geomagnetic Observatory Networks and Short-Term Geomagnetic Storm Forecasting**
（WDC 68-Station & SuperMAG Polar Benchmarks）

## 磁暴提前预警研究阶段归档　2026 年 12 月 27 日

**[阶段小结与全部对照表](docs/storm-research/README.md)**　·　[复算与来源](docs/storm-research/CHECKS.md)　·　[短训练试验](docs/storm-research/pilot/README.md)

在 2015—2024 年的 178 场 Dst 首次越线中，模拟只有 Dst 晚到两小时，整套发报方案 J 相对异步基准 A 从 34 场早报增至 47 场，虚警从 119 次减至 81 次。两者都使用台站。单独考察最新站值时，它们对填补过去一小时缺失的 Dst 帮助最大，对未来两小时的预测帮助有限。结论限于历史回放。

|研究记录|原始结果与方法|跨批次汇总|
|---|---|---|
|DeepSeek 协作研究|[十年发报对照](src/autonomous_alert/RESULTS.md) · [延迟下的台站贡献](src/uncertain_alert/RESULTS.md) · [规则搜索](src/continuous_alert/RESULTS.md)|[25 批台站结构研究](src/station_structure/PROGRESS.md) · [14 个模块](src/README.md)|
|Codex 独立研究|[R01—R11 结果](src/conditional_alert/RESULTS.md) · [预登记与方法](src/conditional_alert/README.md)|[七年开发对照表](docs/storm-research/codex.csv) · [年度核验](docs/module-reports/conditional_alert/README.md)|

两条研究线均已收束，仍保留 J。下文保留[组员原版](https://github.com/kanemaverick/geomag-dynamic-graph/tree/77c39dbb2ac2b96fb7cd8f1234ffe9f955a1f7d4)的说明，原版论文、课件、基线代码及数据说明未改动。

---

## 原项目说明

本仓库是课程研究项目《地磁台站动态耦合与磁暴短时预警》的公开基线（tag `v1.0-baseline`），收录论文、课堂汇报材料、科学插图、五月磁暴离线交互图、课堂复核实验、全部分析代码与核验文档。研究主体为 2012–2024 年 WDC Edinburgh 全球 68 个地磁台站小时均值网络与 NASA SPDF OMNI2 太阳风 / 京都 Dst 数据，另含 SuperMAG / BAS 极区（Dst 与 AE）基准与若干附录实验。

> 本仓库只公开**代码、论文成品、插图、演示材料与汇总指标表**。原始地磁台站序列、逐时派生观测表、模型权重与大型离线复现包（约 170 MB 的 `evidence-full.zip` 及 4 个分包）**不在本仓库内**，需要时请按 [docs/DELIVERY.txt](docs/DELIVERY.txt) 向作者索取或按 [data/README.md](data/README.md) 从公开数据中心重新获取。

---

## 三个关键判断

| 想核实什么 | 先看哪里 | 读数时注意 |
|---|---|---|
| 台站的同步是否先于磁暴 | 主文图 2、表 2，补充材料 S2 | 和平静期比差异大；换成已经受扰的相似时刻后区间跨零。首次越线与物理主相起点有别。 |
| 每小时更新连边能否降低误差 | 主文表 4、图 5，补充材料 S4.1 | 动态图平均 RMSE 比持续性预测低 18.3%；仅改变跨站传递后，动态图与单位图相差约 0.026 nT，且对分块方式敏感。 |
| 警报究竟早多久 | 主文图 6、表 8，补充材料 S5.1、S6.2、S9.8 | −50 nT 的 50 次首穿中，24 小时合并后动态图命中 33 场，其中仅 10 场早于目标小时起点。分组、冷却和转阳是三种不同规则。 |

主要读数（2023–2024 测试段，三时效平均）：

- 动态实测图集成 RMSE 比持续性预测低 **18.3%**；
- 动态图 − 单位图的三时效平均 RMSE 差 **−0.02644 nT**，原 48 小时配对区间跨零，结论对分块方式敏感（不足以判定稳定收益，也不能断言等效）；
- −50 nT 首穿预警：命中 **33/50**，其中起点前命中 **10/50**，虚警 **13/46**；
- 49 对事件–对照时段的正相关图密度差 **+5.314 个百分点**（对照已受扰的相似时刻后区间跨零）。

所有预报均为**档案回放**（假设小时结束后观测立即可用），未模拟实时发布延迟与指数修订，不等同于实时预警能力验证。

---

## 目录结构

```
.
├── README.md                     本文件
├── CONTRIBUTING.md               协作、提交与合规约定
├── DATA_AND_ACKNOWLEDGEMENTS.md  数据来源、致谢、许可与使用边界
├── .gitignore
├── paper/
│   ├── pdf/                      主论文、补充材料、两页摘要（PDF）
│   ├── docx/                     可编辑主文（署名栏留空）
│   ├── typst-source/             论文 Typst 源稿与制图数据（build.py）
│   ├── word-source/              Word 导出工具（DOCX 重建）
│   └── references/               参考文献元数据（BibLaTeX / CSL JSON / 索引）
├── slides/
│   ├── 01_课堂汇报.pptx
│   ├── 02_课堂汇报.pdf
│   ├── 03_逐页讲解.md
│   └── source/                   课件导出源码与素材
├── figures/                      29 幅科学插图（矢量 PDF + 300 dpi PNG + 图号对照表）
├── interactive/
│   ├── 05_磁暴交互图.html        2024 年 5 月磁暴离线交互图（单文件、断网可用）
│   └── source/                   交互图源码与 144 小时派生数据（data.json）
├── quicklab/                     课堂复核实验（lab.py / lab.ipynb / results.txt）
├── src/                          26 个分析与审计模块（代码 + 汇总指标表）
├── docs/                         核验与审计文档、各模块 README/RESULTS 汇总
└── data/                         data/README.md：数据来源、接口与重建说明
```

---

## 快速开始

### 1. 课堂复核实验（无需原始数据）

`quicklab/` 从已存档的逐时预测复算主表、五月谷值、七日块配对区间与警报台账。公开仓库未包含 4.2 MB 的 `forecast.npz`（含 1,416,042 个逐时预测，可反推历史 Dst），说明见 [quicklab/PUBLIC_RELEASE_NOTE.md](quicklab/PUBLIC_RELEASE_NOTE.md)。

```sh
cd quicklab
# 先从离线包 quicklab.zip 取回 forecast.npz 放在本目录
python3 -B lab.py
python3 -B test_lab.py
```

只想看读数可直接阅读 `quicklab/results.txt`。

### 2. 离线交互图

用浏览器直接打开 `interactive/05_磁暴交互图.html`，无需联网。数据仅覆盖 2024-05-09 01 UTC 至 05-15 00 UTC 的 144 个验证末时；重建方式见 [interactive/README.md](interactive/README.md)。

### 3. 重建论文与演示材料

```sh
cd paper/typst-source
python3 build.py --verify                      # 输出未署名稿
python3 build.py --author '姓名' --out out/    # 生成署名稿
```

需要 Python 3.10+、Typst 0.15.1 与本机字体（Songti SC、PingFang SC、Helvetica Neue、STIX Two Text/Math，字体二进制不随仓库分发）。Word 与课件重建分别见 `paper/word-source/README.md`、`slides/source/README.md`（后者依赖 macOS 本地运行时）。详细步骤见 [docs/源文件说明.md](docs/源文件说明.md)。

### 4. 复算与再训练

`src/` 下每个模块保留原始 `README.md` / `RESULTS*.md`、源码与汇总表，可离线复核的模块直接运行其 `verify.py` / `test_*.py`；需要原始数据的模块请按 [data/README.md](data/README.md) 重建 `hourly.npz` / `hourly_qc.npz` 后按模块 README 运行。完整说明见 [src/README.md](src/README.md)。

---

## 收录与不收录

**收录**：论文 PDF/DOCX 与排版源稿、参考文献元数据、13 页课件与讲稿、29 幅插图、离线交互图及其 144 小时派生数据、课堂复核实验、26 个模块的代码、单元测试、汇总指标表（RMSE/MAE/POD/FAR/CSI、事件与预警台账、配对区间、核验 CSV）、核验与审计文档。

**不收录**（合规红线，详见 [DATA_AND_ACKNOWLEDGEMENTS.md](DATA_AND_ACKNOWLEDGEMENTS.md)）：

- 原始地磁台站观测（`hourly.npz`、`hourly_qc.npz`、`hourly_2025.npz`、WDC 原始 CSV/ZIP、BAS 归档、Deep Blue 原始分钟表、SOPHIE 原始表等）；
- 可重建完整历史 Dst/AE 序列的大型逐时派生表（模型权重 `*.npz`/`*.zip`、`*.csv.gz`、逐时预测/差值大表）；
- 嵌套压缩包（`evidence-full.zip`、`evidence-part-01~04.zip`、教师评阅包、答辩与源文件包、`quicklab.zip` 等）；
- 任何商业字体二进制（`.ttf/.otf/.ttc/.woff/.woff2`）；
- 密钥、令牌与本地绝对路径。

---

## 版本与协作

- 当前基线：`v1.0-baseline`（`git tag -a v1.0-baseline`），冻结论文与复核所对应的材料状态。
- 作者署名与成员分工：**论文与课件的署名栏保持留空**，提交前由小组填写真实姓名、学号与分工（见 [CONTRIBUTING.md](CONTRIBUTING.md)）。
- 协作流程、分支约定与提交前自检见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可与使用边界

本项目仅供**非商业课程教学、评阅与科研复核**。仓库不授予任何第三方数据新的许可：WDC Edinburgh / INTERMAGNET、京都 WDC、NASA SPDF OMNI2、SuperMAG、英国南极调查局（BAS v2.0）、密歇根大学 Deep Blue、UCL SOPHIE 等来源的再利用条件以各自官方条款为准，引用时请保留 [DATA_AND_ACKNOWLEDGEMENTS.md](DATA_AND_ACKNOWLEDGEMENTS.md) 中的全部致谢。代码部分尚未指定开源许可证；如需对外开源，请小组成员商定后补充 `LICENSE`。
