> 交付版的文件位置和重建命令见 [受控复现实验清单](../audit/REPRODUCE.md)。请在新建工作区执行。

# 地磁宏观网络量对未来 3 小时 Dst ≤ −50 nT 首次越线概率边际贡献的探索性附录检验 (`study/risk`)

> **重要定位与局限声明**：本模块独立于连续 Dst 图神经网络主实验与事后物理验证模块，**仅作为附录探索性检验**。由于项目协调者在本检验开展前已查阅过 2023–2024 年物理统计结果，且目标阳性事件极稀（测试期 2023–2024 共 50 次事件、149 个阳性 3 小时窗口 / 15,093 个可发警小时，基线阳性占比 0.987%），本结果属于**2023–2024 年冻结模型历史回放**，**未经独立未来样本前瞻确认，绝不能称为实时业务预报**。

---

## 一、核心结论摘要（公正报告，无预设增益）

在严格冻结训练期（2012–2021）拟合、验证年（2022）无标签冻结第 99 百分位报警线、测试期（2023–2024）零调参样本外评估下：

1. **主检验对比（C − B，宏观网络拓扑量的边际贡献，主模型固定 L2 逻辑回归 `C=1.0`、无类权重）**：
   - 在已控制历史 Dst、已完成太阳风驱动及台站有效数/ΔH 幅值/空间共模解释比（模型 B）的基础上，额外加入 5 项宏观网络拓扑量及其 3 小时差分（模型 C）**未产生正向边际增益，反而在测试期与验证期均出现小幅样本外退化**：
     - **测试期 2023–2024（首要指标，非梯形步阶 Average Precision）**：
       - 模型 A：`AP = 0.5952`（Brier `0.005902`，ROC-AUC `0.9786`）
       - 模型 B：`AP = 0.6030`（Brier `0.005807`，ROC-AUC `0.9806`）
       - 模型 C：`AP = 0.5793`（Brier `0.006039`，ROC-AUC `0.9800`）
     - **7 日连续日历块配对 Bootstrap（`B=2,000`，保留全连续日历网格与掩码，105 块中 42 块含阳性）**：
       - $\Delta\text{AP}_{C-B} = \mathbf{-0.0237}$，95% CI $[-0.0385,\ -0.0114]$（双侧 $p = 0.001$）
       - $\Delta\text{Brier}_{C-B} = \mathbf{+0.000232}$，95% CI $[+0.000066,\ +0.000407]$（Brier 升高即变差，$p = 0.003$）
       - $\Delta\text{ROC-AUC}_{C-B} = -0.000589$，95% CI $[-0.002837,\ +0.001931]$（$p = 0.572$）
     - **14 日连续日历块敏感性（`B=2,000`，53 块中 33 块含阳性）**：
       - $\Delta\text{AP}_{C-B} = -0.0237$，95% CI $[-0.0401,\ -0.0109]$（$p < 0.001$）
       - $\Delta\text{Brier}_{C-B} = +0.000232$，95% CI $[+0.000073,\ +0.000394]$（$p = 0.004$）
     - **验证年 2022（21 次事件、63 个阳性窗口 / 7,999 可发警小时）**：同向表现，`A: 0.6770` → `B: 0.7001` → `C: 0.6818`（$\Delta\text{AP}_{C-B} = -0.0183$，95% CI $[-0.0445,\ +0.0057]$；$\Delta\text{Brier}_{C-B} = +0.000201$）。
2. **台站幅值与共模项边际对比（B − A）**：
   - 测试期逻辑回归 $\Delta\text{AP}_{B-A} = +0.0078$（7 日 95% CI $[-0.0066,\ +0.0229]$，$p = 0.279$，跨越 0 无统计学显著性），$\Delta\text{Brier}_{B-A} = -0.000095$（95% CI $[-0.000269,\ +0.000072]$），$\Delta\text{ROC-AUC}_{B-A} = +0.0020$（95% CI $[+0.0002,\ +0.0040]$）。
3. **辅助非线性对照（固定浅层梯度提升树 GBT：深度 3、120 轮、学习率 0.05、关闭早停、固定种子 42）**：
   - 测试期 `A: AP=0.6112`、`B: AP=0.6055`、`C: AP=0.5983`；$\Delta\text{AP}_{C-B} = -0.0073$（7 日 95% CI $[-0.0199,\ +0.0068]$，$p = 0.268$；14 日 95% CI $[-0.0195,\ +0.0044]$），与主模型结论方向一致，表明**宏观网络拓扑量未能提供独立于 Dst/太阳风/幅值之外的非线性额外增量**。
4. **冻结 2022 第 99 百分位报警线事件级回放（3 小时冷却、一对一命中）**：
   - 测试期 50 次可评估事件下，逻辑回归 A 命中 47（漏 3、虚警 59，POD=0.94，FAR=0.56），模型 B 命中 47（漏 3、虚警 61，POD=0.94，FAR=0.56），模型 C 命中 46（漏 4、虚警 53，POD=0.92，FAR=0.54）；各模型平均提前量相对越线时段起点约 0.98–1.06 h、相对越线时段末约 1.98–2.06 h。

完整方法论证、特征系数、稳定性诊断与不确定性分析见 [REPORT.md](REPORT.md)。

---

## 二、输入数据、时间戳与哈希校验

| 输入文件（逻辑相对路径） | 字节数 | SHA256 | 关键校验 |
| --- | ---: | --- | --- |
| `study/data/hourly_qc.npz` | 75,299,866 | `38f557e8b96798c68cb6e76bd4c40f37dd16cde8a8b5b44164f3eef08916c9df` | `np.load(allow_pickle=False)`；113,976 连续整点 UTC（`2012-01-01T00` 至 `2024-12-31T23`）；68 台站（排除 HER/HON/KAK/SJG）；`B` 形状 `(113976, 68, 3)` |
| `evidence/physics/forecast_features.csv.gz` | 8,076,718 | `1771b8254f71307210c0aed82e9ba3273c2183cbdb511c2aeee476468d541a4c` | 113,976 行严格与 `hourly_qc.npz` 逐小时对齐；`time_end_utc = time_start_utc + 1h`；仅由过去 12h $\Delta H[t-11..t]$ 因果计算，零事后掩码、零未来信息、零标签 |

- **因果发布约定**：索引 `t` 的 `time_start_utc` 标记小时区间 $[t, t+1\text{h})$ 起点，该小时全部观测值仅在 `time_end_utc = t + 1h` 完成后发布。所有差分、滑窗均在 113,976 整点连续网格上完成，禁止先删除缺失或越线行再做差分。
- **数据切分与隔离**：训练 `2012–2021`、验证 `2022`、测试 `2023–2024`，**每个切分头部严格隔离 36 小时、尾部严格隔离 3 小时**（不跨切分读特征或标签）。`-100 nT` 越线在验证年 2022 为 0 次，故预先确定不做 `-100 nT` 概率模型。

---

## 三、依赖环境与复现命令

本模块使用独立 Python 虚拟环境（Python 3.12，`pyproject.toml` + `uv.lock`），主要依赖：`numpy==2.5.5`、`pandas==2.3.3`、`scipy==1.18.1`、`scikit-learn==1.10.0`、`matplotlib==3.11.2`、`pytest==9.2.0`。资源限制：2 线程、2 GB 内存以内（重计算设置 `CODEX_MEMORY_CLASS=heavy`）。

### 在 `study/risk/` 目录运行（或在 `evidence/risk/code/` 解压后同步环境）

```sh
# 1. 创建独立虚拟环境并锁定依赖
uv sync

# 2. 运行全部 9 项防泄漏、切分隔离、时效对齐与指标自算检验（零警告）
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
    uv run pytest -v -W error

# 3. 执行冻结模型训练、样本外评估、2,000 次日历块配对 Bootstrap 与出版级出图
CODEX_MEMORY_CLASS=heavy \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
    uv run python scripts/run_risk.py \
        --data ../data/hourly_qc.npz \
        --physics-features ../../evidence/physics/forecast_features.csv.gz \
        --out results \
        --evidence ../../evidence/risk \
        --n-boot 2000
```

---

## 四、交付物清单（`evidence/risk/`，已排除原始磁场 `.npz`、`.venv` 与私人绝对路径）

- **说明与分析报告**：`README.md`、`REPORT.md`、`manifest.json`、`input_hashes.json`
- **检验与运行日志**：`pytest.log`（9 项严格防泄漏与自算检验全部通过）、`run.log`
- **完整可复现源码包**：`code/`（含 `pyproject.toml`、`uv.lock`、`.python-version`、`src/geomag_risk/`、`scripts/run_risk.py`、`tests/test_risk_pipeline.py`）
- **特征与模型记录**：`feature_manifest.csv`（44 个连续特征出处、公式、窗口与量纲）、`logreg_coefficients.csv`（A/B/C 全部绝对输入列、训练中位数/均值/标准差与系数）、`gbt_feature_importances.csv`、`model_diagnostics.csv`（迭代次数、收敛性、梯度范数与 `newton-cg` 交叉稳定性）
- **逐发报概率表（保留全连续日历网格、掩码与起止时间戳）**：`predictions_val_2022.csv.gz`（8,760 行）、`predictions_test_2023_2024.csv.gz`（17,544 行）
- **事件与报警表**：`events_catalog_2012_2024.csv`（全历史 243 次 24h 平静越线事件及每事件阳性窗口数、边界状态）、`events_eval_val_2022.csv`、`events_eval_test_2023_2024.csv`、`alerts_val_2022.csv`、`alerts_test_2023_2024.csv`、`alert_summary.csv`
- **评估指标与区间表**：`metrics_summary.csv`、`calibration_bins.csv`、`bootstrap_models_ci.csv`、`bootstrap_contrasts_test_7d.csv`、`bootstrap_contrasts_test_14d.csv`、`bootstrap_contrasts_val_7d.csv`
- **矢量 PDF + 300 DPI PNG 图件（`figures/`）**：
  - `fig1_pr_roc_calibration.{pdf,png}`：测试期非梯形 PR 曲线、ROC 曲线与概率校准曲线
  - `fig2_marginal_deltas_bootstrap.{pdf,png}`：7 日主检验与 14 日敏感性配对日历块 Bootstrap 95% 区间（C−B、B−A）
  - `fig3_event_alerts_and_leadtime.{pdf,png}`：2022 P99 冻结报警线命中/漏警/虚警统计与双口径提前量分布
  - `fig4_logreg_coefficients.{pdf,png}`：L2 逻辑回归标准化系数全景与 B/C 层权重对比
