# 复核与重现

本包限非商业科研附录，数据与署名见随附报告、SuperMAG.txt 和数据页 https://doi.org/10.7302/keks-rg16 。引用原研究 https://doi.org/10.1029/2020JA028587 。数据归档按 CC BY-NC 4.0 提供。只在本地处理授权取得的数据，勿发布运行产生的内部观测与逐点误差文件。

将 source.zip 解到交付目录下的 code 子目录，进入 code。以下为 Bash 示例，Windows 可在同一 Python 环境中替换路径、用 PowerShell 设置等名环境变量。P 指向交付目录。全程不需要执行任何归档脚本。

## 无需原始数据的复核

用独立环境中的 Python、NumPy 与 pandas 即可重算表格。画图另需 Matplotlib。交付核查环境为 Python 3.9.6、NumPy 2.0.2、pandas 2.3.3、Matplotlib 3.9.4。

```bash
export CODEX_MEMORY_CLASS=heavy
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
export MPLCONFIGDIR="$PWD/.mpl"
P=..
(cd "$P" && shasum -a 256 -c SHA256SUMS)
python tools/release_tools.py check --release-dir "$P"
python -m src.plot_figures --event-diff-csv "$P/event_diff_dynamic_vs_identity.csv" --bootstrap-csv "$P/bootstrap_intervals.csv" --out-pdf preview.pdf --out-png preview.png
```

逐时刻的 forecast_delta_nT 是预测值减发布时刻 SYM-H。持续性为 0。若有授权的 OMNI 数据，按事件与 UTC 加回发布时刻值，再与对应目标时刻相减即可得每个误差。没有原始数据时，用 event_error_sums.csv 的 n、sse、sae 重算各组的 sqrt(sse/n)、sae/n。跨场汇总先加和分子和分母。相关系数用 pooled_centered_sums.csv 中的 sp / sqrt(ss_obs × ss_pred)，三项分别是组内去均值后的交叉乘积和与两个平方和。phase=all 已含前后两段，不能同三段一起求和。

## 只读归档复核

DATA 可指 main.zip，或直接含 event_01 至 event_37 的 data 目录。若同时有两种来源，可在 verify_pipeline.py 运行中以目录为 --data-dir，追加 --zip-path /path/to/main.zip 执行 ZIP 哈希与目录逐文件核验。无 PyTorch 时跳过网络测试。表 1 的精简时标文件只含事件号、日期、UTC、压力比和类型，供时标核查和分层。其哈希与原表不同。

```bash
DATA=/path/to/main.zip
python tests/verify_pipeline.py --data-dir "$DATA" --skip-torch --predictions-csv "$P/predictions_delta_all_seeds.csv"
python tests/causal_audit.py --data-dir "$DATA"
python tests/archive_check.py --data-source "$DATA" --event-times-csv event_times_audit.csv --release-dir "$P"
```

## 从头再现实验的可选命令

冻结运行使用 Windows 11、Anaconda Python 3.13.5、2 个 CPU 线程。优先使用相同环境或在独立环境按 requirements.txt 指定版本安装，CPU 版 PyTorch 使用官方 CPU wheel 索引。psutil 仅用于采样进程内存，原版来自 Anaconda。跨平台与数值库版本变化可能影响浮点数、早停轮次及最终结果。没有提供权重，复核本次统计无需重训。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.12.1+cpu
python -m pip install -r requirements.txt
python -m src.run_experiment --data-source "$DATA" --event-times-csv event_times_audit.csv --threads 2 --seeds 42 1024 2026 --out-dir private
python tests/verify_pipeline.py --data-dir "$DATA" --predictions-csv private/predictions_all_seeds.csv
python tools/release_tools.py build --frozen-dir private --internal-predictions private/predictions_internal.csv --out-dir derived
python tools/release_tools.py check --release-dir derived
python tests/archive_check.py --data-source "$DATA" --event-times-csv event_times_audit.csv --release-dir derived --write-support
python -m src.plot_figures --event-diff-csv derived/event_diff_dynamic_vs_identity.csv --bootstrap-csv derived/bootstrap_intervals.csv --out-pdf derived/event.pdf --out-png derived/event.png
```

private 目录仅供本地核查，两个 predictions 文件都不可随包分发。内部文件同时含预测水平与误差，可以还原观测。重跑后元数据与日志可能带本机路径，分享前另行检查。版本和哈希见 run_provenance.json 与 event_audit.csv。训练用核心源码与远端逐字节一致。发布时修改了绘图和测试中的联系方式检查，增补了核查及导出脚本。
