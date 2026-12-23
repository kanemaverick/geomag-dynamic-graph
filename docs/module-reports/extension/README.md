# Dst 外推、缺站和边符号的追加研究

该包独立于 2012–2024 主实验。additional-plan.md 记录了北京时间 2026-12-23 02:06 的内部事前约定。此前已经知道主测试结果和 2025 年仅 15 站在库。主测试上的新增机制分析是探索性的。2025 年使用归档资料回报，真实发布时的产品延迟、修订和空站恢复均未模拟。

## 三种情景

| 代码 | 样本与输入 |
|---|---|
| full_2324 | 2023–2024 原 68 站候选集合，保留逐小时真实缺测 |
| masked_2324 | 与上一行完全相同的发报时点，将 2025 年不在库的 53 站从全部历史输入中屏蔽 |
| year_2025 | 2025 年独立时段，保留站序和训练期标准化，不引入 2024 历史特征 |

2025 在库站为 CBI、CKI、CLF、CNB、EYR、GNG、HUA、KDU、KNY、LRV、MCQ、MMB、SBL、TDC、TSU。掩码实验只固定候选站集合，保留 2023–2024 原有的故障和断档。两年组和 2025 年的逐时可用站数、扰动及资料质量都可能不同。年度差值只作描述。

* 数据来自数据组 WDC Edinburgh 小时台站资料、NASA SPDF OMNI2 与 Kyoto Dst，原始文件和台站致谢见相邻数据模块。68 站排序与 IGRF-13 2020.0 中心偶极地磁坐标逐元素一致。B 的单位为 nT，X 北、Y 东、Z 下。地磁地方时仍按原模型简化日下点公式计算。
* 绝对场经过完整连续时间轴上的单小时差分和 48 小时尾随中位数处理。MLT 取小时中点。12 个时序步共同使用原模型的特征顺序和掩码。分块预处理向左重叠 59 小时，经连续实测子段与冻结函数逐元素比对。按原始小时索引生成置换，起点恒为 2012-01-01 00Z，单独读入 2023 或 2025 时不重新编号置换。
* 原始时间 t 为 UTC 小时区间起点。区间 [t,t+1) 完成后发布，验证末为 t+h+1。每个预测段保留段首 59 小时和段末 3 小时，当前与三个未来 Dst 全部有限才计一行。2023–2024 是同一预测段，2025 是另一段。数值表中的 issue_end_utc 和 event_end_utc 为末时，NPZ 的 time 是起点。global 字段缺测置标准化零并附掩码，固定驱动解析基线缺驱动时回退持续性。
* 仅在判别 1 月初是否存在首次越线时补入前一年最后 24 小时 Dst。全段事件以此前连续 24 小时均有限且严格高于阈值、当前首次不高于阈值定义。当年历史不足时的候选标注 left_censored；用前一年末消除左删失后计入全年事件。可报事件至少有一个所需的事前发报时点，另列所有事前时点都具备的 n_complete。misses_all 包括因隔离失去的事件，misses_eligible 仅计可报者。表中 n_events_confirmed_within_segment 对 2023–2024 用完整两年段。
* pre_upto_3h 为主报警口径。当前 Dst 高于阈值，任一 1、2、3 小时预测触线即触发。相邻触发间距不超过 24 小时链式合并，每组与最早未匹配、窗内有触发的真实事件一对一匹配。提前量取窗内最早触发到首次越线的时差。pre_1h 只看下一小时。pre_3h_exact 只看第 3 时效但匹配事前 1–3 小时。risk_3h 要求包含当前的最近 24 个整点全部高于阈值，按先后发报，间距至少 3 小时。FAR 为虚警数除以合并报警数，零报警留空。POD 分别用全年与可报事件数为分母，CSI 分母为相应事件数加虚警数。

## 重建、控制与不确定性

1. 直接使用动态实测图三份解释复现检查点，加载时校验参数摘要。持续性及解析模型无参数。岭回归沿用验证集选定的 α=100，按同一训练集求解一次。MLP、站级 GRU、单位图、地理图和置换图缺少归档权重，沿用原设备、数据、种子和冻结配置重新训练。全部重建模型与主表按原始时标逐行核对，一旦存在差异保留原始对照并报告偏差。主包未改动。
2. 追加绝对值图和带符号图。先计算 13 个水平场强产生的 12 个 ΔH，至少 10 个共同有限样本并有非退化方差才计算 Pearson r。两图均保留 |r|≥0.7，边权分别为 |r| 和 r。有效节点加 1 自环，度取含自环的绝对权重和，左右各乘逆平方根。非负控制图的变换与原模型一致。有效节点由本身至少 10 个有限 ΔH 决定。消息传递和非线性读出完全相同。检验了归一化后两图的绝对权重相等及实际存在负边。
3. 每个 GNN 91,387 个可训练参数，种子 42、123、456。每个种子下初始化逐张量比对。同一批顺序、AdamW、初始学习率 0.0008、权重衰减 0.001、余弦调度、dropout 0.25、梯度裁剪 2、批 256，至多 30 轮。验证目标为 h=1,2,3 的 RMSE 算术均值，改善超过 0.00001 nT 才更新，耐心 9。2012–2021 训练，2022 验证。训练数据对象的 test 索引为空。新增两组同参数单独训练，结果完整保留。模型与测试规则在读出新增成绩前锁定，未以任何外推成绩作选择。
4. 主对比为实测正边图减单位图，机制对比为带符号图减绝对值图，缺站对比为同模型 masked_2324 减 full_2324。负值表示前者 RMSE 较低。每个时效先对三个预测做 float32 等权集成，误差与汇总用双精度。mean3 为各时效统计量算术均值。技能分母为同样本持续性的 MSE 或 RMSE。
5. 时间块依 UTC 起点的年份与连续性分段。若一段有 n 行，在所有完全落于此段的 48 小时起点中有放回均匀抽取 floor(n/48) 个完整块。剩余 r=n mod 48 行另按所有合法 r 小时起点抽取一个连续子块，保持每段的样本量。块之间可重复；块内不跨年、不断时、不首尾拼接，也不把删除缺测后的相邻行当连续时刻。各对比共享同一组抽样索引；同小时屏蔽对照按完全相同的起点配对。2000 次，种子 20261223。每次先累计各时效平方误差再开方，再作三项平均，取差值的 2.5% 和 97.5% 分位数。与原实验环形端点处理不同，区间可能不同。区间不覆盖训练随机性，未校正多重比较。未对不同时段作逐小时配对推断。

## 文件与复核

| 交付路径 | 内容 |
|---|---|
| tables/overview.csv、metrics.csv | 11 模型三情景、逐种子与集成、各时效与三时效均值 |
| tables/reconstruction_27.csv | 原 9 组 × 3 种子，二进制单精度还原后逐时误差最大值、不同值数和 RMSE 对照 |
| tables/training_summary.csv、training_epochs.csv | 21 次训练最优轮次、参数、逐轮学习率和验证值 |
| tables/bootstrap.csv、block_segments.csv | 全部时效的成对差、区间和抽样边界 |
| tables/coverage.csv、*_graph.csv.gz | 有效站数、共同点数合格的站对、非退化站对及正负边数，站对均不含自环且只计一次 |
| tables/first_crossings.csv、warning_summary.csv、warning_ledger.csv | 左删失、发布资格、两套分母、逐报警与漏报明细。台账为集成，汇总含各种子 |
| tables/*_ensemble_errors.csv.gz、moments.csv | 逐小时集成误差和验证相关系数所需的目标方差与目标误差协方差 |
| results/inference/ | 三个情景的无 pickle 数组，time 为 UTC 起点，graph 为五列计数，模型名对应三维误差数组，轴为种子、发报时点、时效。误差定义为预测减观测，单位 nT |
| results/extension_weights.zip | 21 份神经网络参数、岭系数、配置与校验清单。实测动态图权重沿用独立的主模型包 |
| results/config.json、training.log、run_records/ | 训练统计量、固定配置、逐 epoch 输出、参数哈希与耗时 |
| logs/、code/、checksums.json | 版本摘要、冻结源码差异、运行检验、可执行脚本与 SHA-256。无原始观测文件 |

**不依赖原始观测的复核**，在解包后的 evidence/extension 下执行。只需本地 uv 环境。复核用总体方差和协方差，令预测误差为 e，则预测方差为 Var(y)+Var(e)+2Cov(y,e)，可恢复 Pearson r。

```sh
cd code
uv sync --frozen --python 3.12
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
.venv/bin/python review.py --results ../results --tables ../tables
.venv/bin/python plot_extension.py --tables ../tables --dest outputs/figures
```

**独立从头重建**，将 code 内容与 additional-plan.md 放入新的 study/extension，确保相邻 study/data/hourly_qc.npz、study/extdata/hourly_2025.npz 及报告、evidence/model 中的压缩预测、参数及汇总均可用。工作目录为 study/extension。原运行环境为 Windows RTX 4070 SUPER，驱动 610.88，Python 3.10.19、Torch 2.2.1+cu121、NumPy 1.26.3、pandas 2.2.3。训练设备沿用原实验 CUDA 环境。下例使用相对路径及支持 POSIX 语法的终端。仅 CPU 复核可使用锁定的本地 uv 环境，数值内核差异可能造成尾差。

```sh
uv sync --frozen --python 3.12
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
uv run --frozen python -m pytest -q test_plan.py
uv venv --python 3.10.19 .cuda
uv pip install --python .cuda/Scripts/python.exe -r requirements-cuda.txt
PY=.cuda/Scripts/python.exe
$PY -B -u experiment.py --device cuda > training.log 2>&1
$PY -B -u infer.py --device cuda --pack ../../evidence/model/offline_dst.zip > inference.log 2>&1
$PY -m zipfile -e outputs/results.zip work/received
uv run --frozen python score.py
uv run --frozen python review.py
uv run --frozen python plot_extension.py
```

只做推理时，在干净目录跳过训练，将 results/extension_weights.zip 解压到 outputs 并将 results/training.log 复制到当前目录，继续执行 infer.py 及后续命令。只做统计时可直接运行 `uv run --frozen python score.py --results ../../evidence/extension/results --dest outputs/tables`。原运行用本地已有的三份 .pt 参数，脚本以 weights_only=True 和逐文件 SHA 读取；复算示例使用内容等价的纯数值主包。磁场、太阳风、Dst 均需从原始授权接口读取，未随本包分发。package.py 为研究工作区的证据整理工具，不属于必需复核步骤。
