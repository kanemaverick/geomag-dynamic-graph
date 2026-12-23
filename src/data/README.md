> 交付版的文件位置和重建命令见 [受控复现实验清单](../audit/REPRODUCE.md)。请在新建工作区执行。

# Geomag Study — Data Module (`study/data/`)

公开全球地磁台站（WDC Edinburgh）与 NASA SPDF OMNI2 太阳风/Dst 小时实测数据管线与共享数组。

## 共享接口：`hourly.npz`

```python
import numpy as np
with np.load('hourly.npz', allow_pickle=False) as d:
    time = d['time']         # (T,) datetime64[h] UTC continuous, interval start [t, t+1h)
    codes = d['codes']       # (N,) unicode IAGA codes (N=68, excludes HER/HON/KAK/SJG)
    lat = d['lat']           # (N,) float64 geographic latitude (deg)
    lon = d['lon']           # (N,) float64 geographic longitude (deg, [-180, 180])
    mlat = d['mlat']         # (N,) float64 Centered Dipole mlat (deg, IGRF-13 2020.0)
    mlon = d['mlon']         # (N,) float64 Centered Dipole mlon (deg, [-180, 180))
    B = d['B']               # (T, N, 3) float64 absolute field [X_N, Y_E, Z_D] (nT), NaN=missing
    dst = d['dst']           # (T,) float64 Kyoto Dst (nT), NaN=missing
    bz = d['bz']             # (T,) float64 IMF Bz GSM (nT), NaN=missing
    speed = d['speed']       # (T,) float64 solar wind speed (km/s), NaN=missing
    density = d['density']   # (T,) float64 proton density (cm^-3), NaN=missing
    pressure = d['pressure'] # (T,) float64 flow pressure (nPa), NaN=missing
```

- **形状**：`T = 113,976`（`2012-01-01T00` 至 `2024-12-31T23` UTC），`N = 68` 站。
- **SHA256**：`448a6209b5d61e772548abbdf796d4522139c316475aeb483bcefb800f8efd6c`
- **一致 MLT 计算**：直接调用 `scripts/select_stations.py` 中的 `compute_mlt_from_mlon(time + np.timedelta64(30, 'm'), mlon)`。
- **时间划分**：Train `2012–2021` | Val `2022` | Test `2023–2024`（切分边界请预留足够历史与未来缓冲小时；禁止删除缺测后移位）。

## 从头复现步骤（在 `study/data/` 内执行）

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/download_omni.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/select_stations.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/download_wdc.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/build_hourly.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/plot_station_map.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/generate_report.py
uv run pytest -v tests/test_data_interface.py
```

详细审计与致谢见 [DATA_AUDIT_REPORT.md](DATA_AUDIT_REPORT.md) 与 [acknowledgements.md](acknowledgements.md)。
