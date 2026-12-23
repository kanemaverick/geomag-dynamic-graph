# 台站网络与 Dst 小时预报

**主实验仅覆盖 2012–2024。** 先读 RESULTS.md，再读 METHODS_FROZEN.md 开头的阅读说明与勘误。预测是基于事后档案的逐小时回报，假定所有已完成小时的数据立即可用，未模拟观测发布延迟或版本修订。

## 证据索引

| 交付路径 | 核对内容 |
|---|---|
| final_test/metadata.json、metrics_per_seed.csv | CUDA 环境、冻结配置、分段、参数、每种子最优轮次与用时 |
| final_test/predictions_test.csv.gz | 472,014 行，共享时间、观测、9 模型、3 种子及 3 时效预测 |
| recheck/ensemble_metrics.csv | 先逐时平均三种子再计算 RMSE、MAE、Pearson r 和技能 |
| recheck/may2024_ensemble_minima.csv、may2024_aligned_curves.csv | 5 月全月 744 个目标小时、区间起点及预报和验证末时 |
| final_test/bootstrap*.csv、metrics*.csv、swap_graph_sensitivity.json | 配对区间、分年、剔除主暴、固定权重换图 |
| final_test/warning_* | 一对一预警审计，summary 为各模型，ledger 为选定模型逐事件核对 |
| final_test/figures/、interpretation/ | 校正时间的个例图、验证轨迹、预警、模型对照、读出注意力与遮挡 |
| autoresearch/loop-261223-0054/ | 七行 TSV、handoff、负结果、QC 核对、基线配置和逐提交补丁 |
| logs/ | 核验日志、输入版本、逐数组 SHA、27 行训练摘要 |
| offline_dst.zip | 只含实测动态 GNN 三种子数值参数、预处理 JSON 及 SHA256SUMS |
| code/ | 代码、uv.lock、本地环境与原 CUDA 直接依赖 |
| checksums.json | 除自身外全部交付文件的字节数与 SHA-256 |

## 先复算，再考虑重建

在干净工作副本保留 evidence/model、evidence/physics、study/data 的相对位置。把 evidence/model/code 复制为 study/model。若本来就在研究工作区，则直接进入 study/model。所有命令按此布局书写。数据模块提供相同站序的两版小时文件，物理模块提供匹配对。本包不含原始台站时序。只复算集成表时仅需 pandas、NumPy 和压缩预测表。

```sh
cd study/model
uv sync --frozen --python 3.12
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2
cd exp_gnn_dst
PY=../.venv/bin/python
E=../../../evidence/model
D=../../data/hourly_qc.npz
L=$E/autoresearch/loop-261223-0054
mkdir -p outputs/reproduction
R=outputs/reproduction
$PY scripts/ensemble_recheck.py "$E/final_test/predictions_test.csv.gz" "$R"
$PY scripts/verify_tables.py "$E/final_test" "$D"
$PY scripts/run_warning_audit.py --data "$D" --preds "$E/final_test/predictions_test.csv.gz" --out-dir "$R"
$PY scripts/plot_end_utc.py "$D" "$R/may2024_aligned_curves.csv" "$R/figures"
$PY scripts/plot_audited.py "$L/results.tsv" "$E/interpretation" "$R/figures"
$PY -m zipfile -e "$E/offline_dst.zip" "$R/weights"
$PY scripts/offline_dst.py "$D" "$R/weights" --end-label 2024-05-10T23
$PY scripts/audit_offline.py "$D" "$R/weights" "$E/final_test/predictions_test.csv.gz"
$PY -m pytest -q tests -k 'not end_to_end'
```

离线输入遵循数据模块格式，至少连续 60 小时、68 站顺序和固定坐标。end-label 指最近一个已完成小时的区间起点，未给定时取最后一行。仅历史数据即可推理，最后一个 Dst 必须有效。加载器逐项检查 SHA 与站序，纯数值 NPZ 用 allow_pickle=False。模型 zip 中没有 .pt、观测、优化器、可执行文件与系统路径。原解释复现产生的本地权重可用 offline_dst.py 的 --export-from 指定为导出来源，目标选空目录。

## 重建原实验的命令记录

原训练环境为 Windows、Python 3.10.19、PyTorch 2.2.1+cu121、NumPy 1.26.3、SciPy 1.14.1、pandas 2.2.3、Matplotlib 3.9.2。重建时可在 study/model 运行 `uv venv --python 3.10.19 .cuda`，再运行 `uv pip install --python .cuda/Scripts/python.exe -r requirements-cuda.txt`。在支持 CUDA 的环境使用下列相对路径，POSIX 本地 CPU 可改用上文 PY 与 --device cpu。uv.lock 对应独立复核环境，和原 GPU 环境分列。不同设备和数值库可能产生尾差。完整训练使用原始大数组，建议在资源充足的机器复现，内存有限的机器优先使用上述分段复核。

以下操作仅供独立重建，在新工作副本中执行。重放脚本需要 patch 命令。每轮有独立输出目录。原始日志中的历史导出脚本会覆盖图稿，复算时请将新图与表保存在 reproduction 下。

```sh
# 从上述 exp_gnn_dst 位置继续，保留 E、D、L、R
PY=../.cuda/Scripts/python.exe
$PY scripts/replay_search.py "$L" "$R/rounds"
for i in 0 1 2 3 4 5 6
do
  $PY "$R/rounds/iter$i/scripts/run_verify.py" --data ../../../../../../data/hourly.npz --device cuda
  $PY "$R/rounds/iter$i/scripts/run_guard.py" --data ../../../../../../data/hourly.npz
done
$PY scripts/run_verify.py --data "$D" --device cuda --out-json outputs/reproduction/qc_verify.json
$PY scripts/run_guard.py --data "$D"
$PY scripts/run_ablation.py --data "$D" --seeds 42 123 456 --n-boot 2000 --block-len 48 --device cuda --autoresearch-tsv "$L/results.tsv" --out-dir "$R/final_test"
$PY scripts/run_interpretation.py --data "$D" --controls ../../../evidence/physics/controls_dst50_nonoverlap.csv --metrics-csv "$R/final_test/metrics_per_seed.csv" --seeds 42 123 456 --ckpt-dir "$R/checkpoints" --out-dir "$R/interpretation" --device cuda
```

run_interpretation.py 缺少 .pt 时会按冻结配置复现动态实测图训练并保存权重。只需复核现有结果时不运行该步骤。run_guard.py 使用最近一次 Verify 的输出，故每个独立目录先 Verify 再 Guard。run_ablation.py 用相同每种子顺序与初始化，逐模型在 2022 早停并恢复最佳轮次，随后一次性出正式测试表。测试结果没有回流到模型选择。解释、汇总方法校验与展示修正另计。seal.py 是本地研究档案整理脚本，依赖实验仓库和本地交接资料，复算无需运行。

## 来源、版本与局限

* 逐小时站场为 WDC Edinburgh 与合作台站提供，站表、致谢和源文件清单见 study/data/acknowledgements.md 与 provenance_sha256.csv。排除 HER、HON、KAK、SJG。太阳风及 Kyoto Dst 来自 NASA SPDF OMNI2。固定驱动解析基线见 O’Brien 与 McPherron (2000)，doi 10.1029/1998JA000437。原拟合范围之外的深磁暴值应谨慎解释。
* 两地 QC 容器分别以 495486a4、38f557e8 开头，12 个数组的类型、形状、C 顺序字节 SHA 均一致。两端代码除历史导出脚本外一致。完整值见 logs/provenance.json。两端对照事件表 SHA256 为 becfd135fead30a06468764e4adb87674be8edf8debbc5f19fed37ef5e5f4282。
* logs/frozen_training.csv 为原 metrics_per_seed.csv 字段摘录。持久性、解析法与岭回归为确定性结果，重复三个标签不增加独立样本。逐 epoch 控制台日志未保存，只有最终最优轮次与训练时间。独立验证 JSON 仅保留末轮及 QC 轮，七次标量、Guard、提交和回退见原始 TSV 与补丁。第 2 轮学习率、正则与早停联合变化，不可归因到任一单项。历史 handoff 对失败原因的表述应视作假说。
* 原代码使用同种子 Python、NumPy、Torch、CUDA 随机数和固定训练批序。每轮乱序生成器使用 seed×1009+epoch×97+1，动态置换另由种子和原始时标索引决定。未全局强制确定性核。CPU 复核环境为 Python 3.12.13、Torch 2.6.0、NumPy 2.5.5、pandas 3.1.2、SciPy 1.18.1、Matplotlib 3.11.2。
* 复核 SHA 可在 evidence/model 下运行 `python -c 'import json,hashlib,pathlib; m=json.load(open("checksums.json")); assert all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==v["sha256"] for p,v in m.items())'`。
