# Geomag Study — Northward-IMF Dynamic Pressure Pulse Control (`study/pulse/`)

独立实测对照模块：基于密歇根大学 Deep Blue 归档（DOI `10.7302/keks-rg16`，Vidal-Luengo & Moldwin 2021）的 37 次北向 IMF 太阳风动压脉冲事件原始 SuperMAG 逐分钟台站数据，检验动压脉冲本身是否伴随高纬地面地磁网络短时同步增强。

## 依赖与运行方式

本模块仅使用 Python 标准库、`numpy`、`matplotlib`、`pytest`（只读复用同项目 `../data/.venv` 隔离环境，不修改其他模块及依赖）。

```bash
cd study/pulse
# 支持完整 main.zip（默认）或已解压目录 --raw-dir
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ../data/.venv/bin/python scripts/analyze_pulse.py \
    --zip-path main.zip \
    --catalog event-times.csv --out-dir .
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ../data/.venv/bin/python scripts/plot_pulse_figures.py
../data/.venv/bin/pytest -v tests/test_pulse_pipeline.py
```

## 交付产物

- `PULSE_ANALYSIS_REPORT.md`：完整中文方法、数据核验、统计结果与局限性说明
- `supermag_acknowledgements.txt`：逐 37 文件核对一致的SuperMAG 机构致谢摘录（UTF-8，已移除私人联系信息）
- `pulse_data_audit.json`：归档哈希（SHA-1/SHA-256）、行数/哨值/范围/时间窗审计与统计总览
- `pulse_summary_metrics.csv` / `pulse_per_event_results.csv` / `pulse_epoch_curves.csv`：汇总统计、逐事件明细（含 `event_15` 剔除记录）与超叠加时间曲线
- `pulse_snapshot_event01.json`：预先指定首个有效事件（Event 01）极坐标网络前后快照数据
- `figures/pulse_synchrony_summary.{pdf,png}` & `figures/pulse_network_snapshot_event01.{pdf,png}`：矢量 PDF 与 300 dpi PNG
