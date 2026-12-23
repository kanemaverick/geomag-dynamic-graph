# 受控复现实验清单

## 先确认要复核哪一步

| 目的 | 所需输入 | 做法 |
|---|---|---|
| 核对归档统计和日历块敏感性 | 随包 CSV、JSON、TSV、预测明细 | 运行下方轻量命令。无网络、无权重、无全量台站档也可运行 |
| 验证程序的时间边界 | 随包模型预处理源码和合成数据 | 单独运行 `probe.py` |
| 独立从观测重建核心站点统计 | 上述文件加本人获准取得的 `hourly_qc.npz` | 运行 `check.py --qc`，不修改数组 |
| 从头生成各表 | 发布方数据、联网取数条件、独立环境、训练资源 | 按后文另建工作区，逐组运行。当前 QA 没有执行这一层 |

### 离线入口

运行 `python -B audit/verify_all.py` 完成当前证据包的离线复核。请先确认来源可信，脚本会执行包内的模型预处理、跳变、预警和回放源码。原始工作区没有根清单时仅跳过交付完整性与净化检查。[补充核验](ADDITIONS.md)列出各新增模块和检查范围。以下旧命令可以分开执行。

工作目录为解压后的 `evidence`。本次实际环境为 macOS arm64、Python 3.9.6、NumPy 2.0.2、pandas 2.3.3。快速复核仅需 Python、NumPy、pandas，建议预装本次版本或在隔离环境用 Python 3.11、NumPy 2.x、pandas 2.2–2.3。下面的运行命令本身不下载软件。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python audit/check.py
python audit/calendar_ci.py --verify audit/calendar_ci.csv
python audit/probe.py
python audit/packcheck.py
```

`check.py` 自动找脚本所在目录的上级，也支持 `--root`。每项在箭头后列出输入，失败返回非零。`calendar_ci.py` 只读预测明细，另见 [日历块规则](CALENDAR.md)。`probe.py` 仅在信任源码时运行，它从发布版 `dataset.py` 选取预处理函数和数据类原函数体执行，不加载 torch。`packcheck.py` 是独立的发布检查，发现待审项会返回 1，不代表统计失败。它不修改或清理证据。

## 新建独立工作区

下列命令供**另一次**重建使用。以 Bash 为例，在 `evidence` 根目录开始，保持同一 shell。此处假定已装 uv、curl、unzip 并能从锁文件所指定软件源获取包，或已有兼容的离线缓存。`W` 为新目录。只向其中写新结果。不要将模块导出器指向原交付目录。

```bash
set -eu
E="$PWD"
W="$(mktemp -d "$E/../geomag-replay.XXXXXX")"
S="$W/study"
mkdir -p "$S/data/raw/wdc" "$S/data/figures" "$S/physics" "$S/model" "$S/risk" "$S/pulse" "$S/substorm" "$S/short" "$W/evidence/physics"
export UV_CACHE_DIR="$W/uv-cache" MPLCONFIGDIR="$W/mpl" MPLBACKEND=Agg
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CODEX_MEMORY_CLASS=heavy
cp -R "$E/data/scripts" "$E/data/tests" "$S/data/"
cp "$E/data/pyproject.toml" "$E/data/uv.lock" "$E/data/selected_stations.json" "$S/data/"
cp "$E/data/ne_110m_land.geojson" "$S/data/raw/"
for m in physics model risk; do cp -R "$E/$m/code/." "$S/$m/"; done
cp -R "$E/model/autoresearch" "$S/model/exp_gnn_dst/"
L="$E/physics/station_influence/code"
cp "$L/station_influence.py" "$S/physics/src/geomag_physics/"
cp "$L/run_station_influence.py" "$L/verify_station_influence.py" "$S/physics/scripts/"
cp "$L/test_station_influence.py" "$S/physics/tests/"
cp -R "$E/substorm/src" "$S/substorm/"
cp -R "$E/pulse/scripts" "$E/pulse/tests" "$E/pulse/event-times.csv" "$S/pulse/"
unzip -q "$E/short/source.zip" -d "$S/short"
```

上下游最小布局是 `study/data`（共享输入）、`study/physics/results`、`study/model/exp_gnn_dst`、`study/risk`，以及跟 `study` 并列的 `evidence/physics`（风险单测按固定位置查找特征）。分钟级三模块各自独立。源码包装层 `code/` 不在实验路径中。定义站点影响模块的四个文件需按上面命令分别归位。解压软件若产生 `._*`、`__MACOSX` 等附加元数据，无须执行。

## 1. 共享小时输入

**保持冻结站表**时使用交付的 `selected_stations.json` 直接下载，可跳过下一代码段。**复查选站**时，先补齐下面两份元数据。选站脚本直接读取这两个文件，`download_wdc.py` 对它们只做存在性检查及摘要。两网址取自随包脚本的核心文件清单。使用最新台站元数据可能改变经纬度或选站结果。

```bash
cd "$S/data"
uv sync --frozen --python 3.12
curl -fL 'https://wdcapi.bgs.ac.uk/metadata/observatory-metadata?historical_instruments=false' -o raw/wdc/observatory_metadata.json
curl -fL 'https://wdcapi.bgs.ac.uk/data/data-availability/hour?start_dt=2012-01-01&end_dt=2025-01-01&formatting=simple-json' -o raw/wdc/availability_hour_2012_2024.json
.venv/bin/python scripts/select_stations.py
mv selected_stations.json selection_rebuilt.json
cp "$E/data/selected_stations.json" .
.venv/bin/python - <<'PY'
import json
a,b=[json.load(open(f,encoding="utf-8")) for f in ("selected_stations.json","selection_rebuilt.json")]
print("站码顺序一致",a["codes"]==b["codes"],"站表内容一致",a["stations"]==b["stations"])
PY
```

**实际构建顺序**如下。原始版本与 QC 版分别保留。仅运行数据模块早期 README 中的 `build_hourly.py` 不会生成 QC 文件。`audit_qc_version.py` 还会生成两张 QC 覆盖表。底图要放在 `raw/ne_110m_land.geojson`。

```bash
cd "$S/data"
uv sync --frozen --python 3.12
for f in download_omni download_wdc build_hourly build_hourly_qc audit_qc_version; do
  .venv/bin/python "scripts/$f.py"
done
.venv/bin/python -m pytest -q tests/test_data_interface.py
.venv/bin/python scripts/plot_station_map.py
.venv/bin/python scripts/generate_report.py
.venv/bin/python - "$E" <<'PY'
import json,sys
from pathlib import Path
f="hourly_qc_version_diff.json"
a,b=[json.loads(p.read_text(encoding="utf-8"))["per_array_sha256_hourly_qc"]
     for p in (Path(f),Path(sys.argv[1])/"data"/f)]
print("数组差异",sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k)))
if a!=b:
    raise SystemExit("重取的数组与实验快照不同，请分版本报告")
PY
```

- NASA SPDF [OMNI2 低分辨率](https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/) 的 `omni2_YYYY.dat` 取 2012–2024 年。按 `omni2.text` 的 1 起算字段 17、24、25、29、41 读 GSM Bz、密度、速度、动压、Kyoto Dst。小时观测标记起点。OMNI 已做时间配准，不再另加传播延迟。`data/omni_audit.json` 记录了快照中的暂定 Dst 年份，后续修订会影响复跑。
- [WDC Edinburgh](https://wdc.bgs.ac.uk/how-to-guide) 的 `/data/zipped-data/hour/{code}` 使用原始方向 CSV，覆盖 2012-01-01 至 2025-01-01 的小时网格。`download_wdc.py` 可在服务端返回 413 时拆分。逐文件 URL、大小与摘要见 [来源表](../data/provenance_sha256.csv)。其中部分相对路径含 Windows 分隔符，需换为本机分隔符。重新压缩 ZIP 会改变外层摘要，最终比较每个数组的 dtype、shape 和连续内容 SHA-256。
- 原始数据及联系信息留在本机。重新生成的 WDC 元数据、日志、报告须重新做发布审查。使用前核对 [数据致谢](../data/acknowledgements.md) 及发布方条件。这里按随包脚本和清单核准取数路径，未重新联网测试服务。

用已有审计环境从 `evidence` 运行增强核验。若另开终端，将 `W` 设为上方工作区。

```bash
cd "$E"
python audit/check.py --qc "$W/study/data/hourly_qc.npz"
```

## 2. 物理网络、站点删除与概率附录

必须保留 `hourly_qc_report.json` 和 `hourly_qc.npz` 在同一目录。物理诊断读取事后识别的跨阶跃差分时刻。供预测用的 `forecast_features.csv.gz` 单独重算受影响时段，不套用事后掩码。

```bash
cd "$S/physics"
uv sync --frozen --python 3.12
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_physics.py --data ../data/hourly_qc.npz --out results --no-evidence-copy
.venv/bin/python scripts/run_station_influence.py --primary-results results --no-evidence-copy
.venv/bin/python scripts/verify_station_influence.py --primary-results results --no-evidence-copy
cp results/forecast_features.csv.gz results/controls_dst50_nonoverlap.csv results/controls_at_risk_dst50_nonoverlap.csv "$W/evidence/physics/"

cd "$S/risk"
uv sync --frozen --python 3.12
.venv/bin/python -m pytest -q -W error
.venv/bin/python scripts/run_risk.py --data ../data/hourly_qc.npz --physics-features ../../evidence/physics/forecast_features.csv.gz --out results --n-boot 2000
```

风险检验也可直接用交付的 `physics/forecast_features.csv.gz` 复制到 `$W/evidence/physics/`。先核对它与 QC 数组分别对应 `risk/input_hashes.json` 中的版本。复算时新生成的 gzip 头可能改变整文件摘要。禁止把带未来事件或事后标注的拓扑表代入。

## 3. 小时模型

下列命令为**可移植环境**。`model/code/pyproject.toml` 约束 Python 3.11 至 3.12，原运行 `model/final_test/metadata.json` 记录 Python 3.10.19、torch 2.2.1+cu121、NumPy 1.26.3、SciPy 1.14.1、pandas 2.2.3、Matplotlib 3.9.2、CUDA。两套环境不能视为完全相同。若要尽量靠近训练环境，在支持该 CUDA 构建的机器另建 Python 3.10.19 环境，按上述版本安装，改用其解释器直接运行源码。跨设备、线程与数值库变化可能改变早停和权重。

```bash
cd "$S/model"
uv sync --frozen --python 3.12
.venv/bin/python -m pytest -q
cd exp_gnn_dst
PY=../.venv/bin/python
"$PY" scripts/run_verify.py --data ../../data/hourly_qc.npz
"$PY" scripts/run_guard.py --data ../../data/hourly_qc.npz
"$PY" scripts/run_ablation.py --data ../../data/hourly_qc.npz --seeds 42 123 456 --device auto --block-len 48 --n-boot 2000 --autoresearch-tsv autoresearch/loop-261223-0054/results.tsv
"$PY" scripts/run_warning_audit.py --data ../../data/hourly_qc.npz --preds outputs/final_test/predictions_test.csv.gz --out-dir outputs/final_test
"$PY" scripts/ensemble_recheck.py outputs/final_test/predictions_test.csv.gz outputs/recheck
"$PY" scripts/plot_end_utc.py ../../data/hourly_qc.npz outputs/recheck/may2024_aligned_curves.csv outputs/final_test/figures
```

- `run_verify.py` 会训练。`run_ablation.py` 默认数据参数可能指向 `hourly.npz`，必须显式指定 QC 版。探索轮使用旧版数组，冻结后用 QC 重拟合。上述流程不重放旧提交和被放弃候选。实验代码未锁定原 GPU 的全部随机内核，种子固定不能保证逐位相同。
- 单独从归档复核集成三表只需 NumPy 和 pandas。从实验目录运行 `python scripts/ensemble_recheck.py "$E/model/final_test/predictions_test.csv.gz" outputs/recheck`。上方最后一行另用 torch 和 QC 数组把 5 月图调整到小时末，与主脚本的初始图同名，务必限定在新工作区。
- 仅重算预警时，可跳过训练，在实验目录将 `--preds` 改为 `"$E/model/final_test/predictions_test.csv.gz"`，输出另设 `--out-dir outputs/replay_alerts`。还需本机 QC 数组。
- 另做读出权重与遮蔽分析时，先检查 `outputs/final_test/metrics_per_seed.csv`，再运行下方命令。主消融脚本不随包提供权重。解释脚本缺少检查点时会重训三次动态图。已有检查点会直接读入，不要混用不同实验的权重。

```bash
cd "$S/model/exp_gnn_dst"
../.venv/bin/python scripts/run_interpretation.py --data ../../data/hourly_qc.npz --controls ../../physics/results/controls_dst50_nonoverlap.csv --metrics-csv outputs/final_test/metrics_per_seed.csv --seeds 42 123 456
```

### 只验证冻结权重

`model/offline_dst.zip` 内的三组数值参数是动态图专用推理包。它们可以直接用来验证已导出预测。此包与解释脚本要求的 torch 检查点格式不同。包内参数量与每个权重文件的 SHA-256 均在组包时检查。下列命令使用前文的可移植模型环境。CPU 与 CUDA 输出允许有数值差异。

```bash
cd "$S/model/exp_gnn_dst"
PY=../.venv/bin/python
D=../../data/hourly_qc.npz
R=outputs/reproduction
mkdir -p "$R"
"$PY" -m zipfile -e "$E/model/offline_dst.zip" "$R/weights"
"$PY" scripts/offline_dst.py "$D" "$R/weights" --end-label 2024-05-10T23
"$PY" scripts/audit_offline.py "$D" "$R/weights" "$E/model/final_test/predictions_test.csv.gz"
"$PY" scripts/verify_tables.py "$E/model/final_test" "$D"
"$PY" scripts/plot_audited.py "$E/model/autoresearch/loop-261223-0054/results.tsv" "$E/model/interpretation" "$R/figures"
```

七轮配置可用 `"$PY" scripts/replay_search.py "$E/model/autoresearch/loop-261223-0054" "$R/rounds"` 重放，需可用的 patch 命令及尚不存在的目标目录。它只还原候选源码。若需复验候选，从 `exp_gnn_dst` 执行 `"$PY" "$R/rounds/iter0/scripts/run_verify.py" --data "$S/data/hourly.npz"` 等，使用原版输入并逐轮记录。不要将历史导出脚本指向交付目录。

## 4. SOPHIE 分钟级研究

[UCL EPT80 目录](https://doi.org/10.5522/04/25671921.v1)由 SuperMAG SML 派生，作为事件标签。站点观测另取 WDC Edinburgh 2022 年分钟均值，XYZF，另取 ESK 3 月 HDZF 交叉检验。站码和具体 URL 见 [下载清单](../substorm/metadata/download_manifest.csv)。第 02 步在缺档时自动下载 [目录 CSV](https://ndownloader.figshare.com/files/45803754)，核对来源记录中的 MD5 `82f9fcf273a8d0300492ee3ee7dee848`。显式传工作目录和目录文件，避免采用原机器默认参数。

```bash
cd "$S/substorm"
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r src/requirements.txt
PY=.venv/bin/python
"$PY" -m unittest discover -s src/tests -v
"$PY" src/01_download_wdc.py --work-root . --workers 3
"$PY" src/02_prepare_events.py --work-root . --sophie-path raw_sophie/SOPHIEdataset.csv
"$PY" src/03_network_analysis.py --work-root .
"$PY" src/04_make_figures.py --work-root .
"$PY" src/05_cross_validate.py --work-root . --sophie-path raw_sophie/SOPHIEdataset.csv
```

## 5. 动压脉冲与短窗外推

两者共用密歇根大学 Deep Blue [动压事件归档](https://doi.org/10.7302/keks-rg16)，对应 [原研究](https://doi.org/10.1029/2020JA028587)。按发布方条件取得 `main.zip`，放到 `$W/main.zip`。摘要来自 `pulse/pulse_data_audit.json` 与 `short/run_metadata.json`。读取归档中数据文件即可。保留两组的 SuperMAG 致谢。不要把原始观测、内部逐点误差、模型权重或整份归档打入交付包。

```bash
cd "$S/pulse"
DATA="$W/main.zip"
printf '%s  %s\n' 65fc95aa01d666a5de29459c2112d1d1f2c0d81a1f19d6cdaecd32981a7ac364 "$DATA" | shasum -a 256 -c -
../data/.venv/bin/python scripts/analyze_pulse.py --zip-path "$DATA" --catalog event-times.csv --out-dir .
../data/.venv/bin/python scripts/plot_pulse_figures.py
../data/.venv/bin/python -m pytest -q tests/test_pulse_pipeline.py
```

短窗组可单独用快速复核环境跑 `python "$S/short/tools/release_tools.py" check --release-dir "$E/short"`。下方是从头训练与复查命令。若只跑短窗组，先定义 `DATA="$W/main.zip"`。启动目录为 `source.zip` 解压后的根，其下直接有 `src`、`tests`、`tools`。

```bash
cd "$S/short"
uv venv --python 3.13 .venv
PY=.venv/bin/python
uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cpu torch==2.12.1+cpu
uv pip install --python "$PY" -r requirements.txt
"$PY" tests/verify_pipeline.py --data-dir "$DATA" --skip-torch --predictions-csv "$E/short/predictions_delta_all_seeds.csv"
"$PY" tests/causal_audit.py --data-dir "$DATA"
"$PY" -m src.run_experiment --data-source "$DATA" --event-times-csv event_times_audit.csv --threads 2 --seeds 42 1024 2026 --out-dir private
"$PY" tests/verify_pipeline.py --data-dir "$DATA" --predictions-csv private/predictions_all_seeds.csv
"$PY" tools/release_tools.py build --frozen-dir private --internal-predictions private/predictions_internal.csv --out-dir derived
"$PY" tools/release_tools.py check --release-dir derived
"$PY" tests/archive_check.py --data-source "$DATA" --event-times-csv event_times_audit.csv --release-dir derived --write-support
```

此处重建的是事件内短窗预报。只有 `predictions_delta_all_seeds.csv` 不能恢复完整观测，离线模式用 `event_error_sums.csv` 和 `pooled_centered_sums.csv` 复算。完整图表命令及环境差异见 [短窗说明](../short/REPRODUCE.md)。


## 6. 2025 年资料与新副本

若包中有 `extdata`，保留其与 `data` 的同级关系，按 [独立资料清单](../extdata/README.md) 用它自己的 `requirements.txt`，依次执行 `fetch.py`、`build.py`、`audit.py`、`verify.py`。四步都指向同一新目录，最后一步还传入 `--expected reports/arrays.csv`。脚本校验共享模块源码哈希，切勿改动三个上游读数脚本。下载来源见 `extdata/reports/provenance.csv`。归档不含 2025 原始观测。附加的 2025 年检查只覆盖台站有效数、时间轴和越线台账，没有独立生成 2025 年预测。

### 逐时密度跃变

若附 `jumps`，从 `evidence` 根目录执行 `python -B jumps/code/run.py --verify`。它只读逐时特征、两份配对表、风险预测中的 Dst 和训练资格时段。若要从 QC 重新确定训练资格，在上文独立工作区重建站网后，运行下列命令。以归档特征重建时先将 `forecast_features.csv.gz`、`controls_dst50_nonoverlap.csv`、`controls_at_risk_dst50_nonoverlap.csv` 放到 `$W/evidence/physics/`。

```bash
mkdir -p "$S/jumps"
cp "$E"/jumps/code/*.py "$S/jumps/"
cd "$S/jumps"
python -B run.py
```

### 追加试验

[增补核查](ADDITIONS.md)给出真实工作目录、单项离线命令、输入边界和重建顺序。有关 2025 的上一节仅指资料模块 `extdata` 自身，扩展预测另在 `extension`。请把从头重建、重画和新摘要全部放在另建的工作区。

### 无历史、延迟和早报机会

- 统一核验只需 Python、NumPy、pandas。用 `python -B audit/common_alerts.py` 和 `python -B audit/blind_pairs.py` 核对三情景预警、配对差及事件交叠。从各自模块根执行 `python -B verify.py` 可另跑 [blind](../blind/README.md)、[latency](../latency/README.md) 原组核验。请遵照各模块声明的独立环境版本。原组运行时警告与复算限制见[增补记录](ADDITIONS.md)。
- 若从头训练，在独立工作区分别复制附加情景源码、依赖和本组方案，工作目录为该组根。两组 prep.py 对 `../data/hourly_qc.npz` 固定了训练机容器摘要。相同数组若打包格式不同仍会被拒绝，请按共享输入核验说明先查容器与各数组摘要。另保留同级 `model/final_test/predictions_test.csv.gz` 给 regular.py 生成常规对照。附加情景的权重文件未分发。训练和新推理需要另外配置 PyTorch，不能用离线核算替代。
- 在证据根执行 `python -B opportunity/verify.py` 仅按 PR 曲线和分块计数复核，`python -B audit/opportunity_check.py` 再从逐时预测重新排序。[ABG 重放](ABG.md)使用常规主模型参数和授权输入，快检只需执行 `python -B audit/abg.py`。

### 净化组包

从 evidence 根目录运行。组包只依赖 Python 标准库及同目录的 `packcheck.py`。默认选择八个核心模块及已封存的 `extdata`、`extension`、`jumps`、`lead`、`basdata`、`polar5`、`replication`、`replay`、`window`、`aecheck`、`polar`、`phase`、`state`、`state2`、`latency`、`readout`、`blind`、`opportunity`。ZIP 整包和独立分包请按[交付步骤](BUNDLE.md)执行。先在内存检查补丁、权重结构、元数据变换与代码语法，目标目录必须尚不存在。后续更新模块时从保存原证据的目录再次组包，为 `--output` 换一个新目录。新文件类型、意外压缩成员或疑似个人信息需要人工复查。生成的根清单包括包中除自身外的每个文件。执行复核时将重定向的日志写在包外，避免改变文件集合。

```sh
python -B audit/package.py --plan
python -B audit/package.py --output ../distribution/fresh-evidence
cd ../distribution/fresh-evidence
python -B audit/verify_all.py
```

默认拒绝覆盖已有目录。对净化副本重新执行组包不需要原仓库、Git、原料、密钥或用户配置。未识别的文件类型和新增模块仍需人工审查。
