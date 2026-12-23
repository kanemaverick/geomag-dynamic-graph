# 数据说明（data/）

本目录只放**说明文档**与小型公开元数据，**不存放原始地磁台站观测或可重建完整历史 Dst/AE 序列的逐时派生表**。原始数据的获取、清洗与接口约定见下文；完整致谢与使用边界见仓库根目录 [DATA_AND_ACKNOWLEDGEMENTS.md](../DATA_AND_ACKNOWLEDGEMENTS.md)。

## 1. 数据来源

| 数据 | 内容 | 获取入口 | 说明 |
|---|---|---|---|
| WDC Edinburgh 小时均值 | 68 个地磁台站绝对场三分量 X/Y/Z（nT）小时均值，2012-01-01T00 至 2024-12-31T23 UTC，共 113,976 小时 | <https://wdc.bgs.ac.uk/how-to-guide>（`file_format=csv&orientation=original`） | 2012–2021 训练期选站；显式排除 Dst 四构成站 HER/HON/KAK/SJG；62 站属 INTERMAGNET |
| NASA SPDF OMNI2 小时档 | IMF Bz（GSM）、太阳风速度、质子密度、动压、京都 Dst | <https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/> | 2012–2020 为 Final Dst，2021–2024 为 Provisional Dst |
| 京都 WDC Dst | 预报目标、事件定义与版本核对 | <https://wdc.kugi.kyoto-u.ac.jp/> | 经 OMNI2 集成分发；2025 年逐时与 OMNI2 一致 |
| Natural Earth 1:110m 陆地 | 地图底图（公有领域） | <https://www.naturalearthdata.com/> | 仓库内保留 `src/data/ne_110m_land.geojson`（138 KB） |
| BAS v2.0 | 极区台站分箱观测（1997–2008、2005、2022 等） | <https://doi.org/10.5285/4013dcb3-5151-44ae-9bae-885943139600> | 用于 `src/polar`、`src/basdata` 等模块 |
| UCL SOPHIE 目录 / SuperMAG SML | 亚暴事件（2006–2008、2022） | <https://doi.org/10.5522/04/25671921.v1> | CC BY-NC-SA 4.0 |
| 密歇根大学 Deep Blue 动压脉冲事件 | 37 次北向 IMF 动压脉冲事件分钟数据 | <https://doi.org/10.7302/keks-rg16> | CC BY-NC 4.0，用于 `src/pulse` |

## 2. 主实验共享数组接口（`hourly.npz`）

主实验与各模块统一读取两版小时文件：`hourly.npz`（原始清洗）与 `hourly_qc.npz`（附加 QC 掩码）。**两者均不随本仓库分发**，需按下节步骤在本地重建，或向作者索取离线复现包。

```python
import numpy as np
with np.load('hourly.npz', allow_pickle=False) as d:
    time    = d['time']     # (T,) datetime64[h] UTC 连续，区间起点 [t, t+1h)
    codes   = d['codes']    # (N,) IAGA 站码，N=68（排除 HER/HON/KAK/SJG）
    lat     = d['lat']      # (N,) 地理纬度 (deg)
    lon     = d['lon']      # (N,) 地理经度 (deg, [-180, 180])
    mlat    = d['mlat']     # (N,) 中心偶极磁纬 (deg, IGRF-13 2020.0)
    mlon    = d['mlon']     # (N,) 中心偶极磁经 (deg, [-180, 180))
    B       = d['B']        # (T, N, 3) 绝对场 [X_N, Y_E, Z_D] (nT)，NaN=缺测
    dst     = d['dst']      # (T,) 京都 Dst (nT)
    bz      = d['bz']       # (T,) IMF Bz GSM (nT)
    speed   = d['speed']    # (T,) 太阳风速度 (km/s)
    density = d['density']  # (T,) 质子密度 (cm^-3)
    pressure= d['pressure'] # (T,) 动压 (nPa)
```

- 形状：`T = 113,976`（2012–2024），`N = 68`。
- `hourly.npz` SHA-256：`448a6209b5d61e772548abbdf796d4522139c316475aeb483bcefb800f8efd6c`（75.46 MB）。
- `hourly_qc.npz` 在其基础上附加 QC 掩码，SHA-256 见 `src/data/hourly_qc_report.json` 与 `src/audit/` 清单。
- 时间划分：Train 2012–2021 ｜ Val 2022 ｜ Test 2023–2024；禁止先删除缺测再滑窗移位。
- 因果约定：时间戳 `t` 标记区间 `[t, t+1h)` 起点，该小时均值在 `t+1h` 之后才可发布；预测目标时刻不得使用同小时或未来信息。
- MLT 计算：调用 `src/data/scripts/select_stations.py` 中的 `compute_mlt_from_mlon(time + np.timedelta64(30, 'm'), mlon)`。
- 2025 年独立资料另存为 `hourly_2025.npz`（1,760,455 B，SHA-256 `a92c707479a2c5828e55dc85920d62753c9a8e0be840c0c47223376becda47c8`），仅 15 站有档，接口同上，同样不随仓库分发。

## 3. 从公开源重建

在 `src/data/` 目录内执行（需要 Python 3.10+ 与 uv；OMP 线程数建议 2）：

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/download_omni.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/select_stations.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/download_wdc.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/build_hourly.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/plot_station_map.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/generate_report.py
uv run pytest -v tests/test_data_interface.py
```

随后运行 `scripts/build_hourly_qc.py` 生成 `hourly_qc.npz`，并用 `scripts/audit_qc_version.py` 复核版本差异。极区 BAS 数据的重建步骤见 `src/basdata/README.md`（需预留约 20 GB 磁盘，逐月处理）。

详细审计见 [../docs/DATA_AUDIT_REPORT.md](../docs/DATA_AUDIT_REPORT.md) 与 `src/data/README.md`。

## 4. 本目录与仓库内的数据文件

- `data/README.md`：本文件。
- `src/data/`：数据管线代码、站表元数据（`selected_stations.json`、`station_summary*.csv`、`yearly_coverage*.csv`）、审计 JSON 与公有领域底图。
- `interactive/source/data.json`、`interactive/source/hourly_check.csv`：仅覆盖 2024 年 5 月 9 日–15 日（144 个验证末时 / 156 小时）的派生网络与固定预报，不含原始台站序列。
- `paper/typst-source/review/may2024.csv`：OMNI2 2024 年档第 131–132 日的 30 行绘图节选。
- `paper/typst-source/review/plots/may_forecast.csv`：2024 年 5 月 144 个验证时段的九模型三时效集成预报。

## 5. 不随仓库分发的内容

- 原始观测：`hourly.npz`、`hourly_qc.npz`、`hourly_2025.npz`、`omni.npz`、WDC 原始 CSV/ZIP、BAS 归档、`polar.npz`、`polar5.npz`、Deep Blue 原始分钟表、SOPHIE 原始目录。
- 逐时派生大表与模型权重：`predictions_test.csv.gz`、`*_ensemble_errors.csv.gz`、`hourly_topology_2020_2024.csv.gz`、`short/predictions_delta_all_seeds.csv`、`audit/abg_deltas.csv`、各模块 `*.npz` 与 `*.zip` 权重包。
- 大型离线复现包：`evidence-full.zip`（170,342,860 B）与 `evidence-part-01~04.zip`，合并与校验方式见 [../docs/DELIVERY.txt](../docs/DELIVERY.txt)；课堂复算包 `quicklab.zip` 中的 `forecast.npz` 说明见 [../quicklab/PUBLIC_RELEASE_NOTE.md](../quicklab/PUBLIC_RELEASE_NOTE.md)。

需要这些文件时，请向课程研究团队索取离线包，或按来源条款自行从各数据中心下载并核对 SHA-256。请勿将重建出的原始序列提交到本仓库。
