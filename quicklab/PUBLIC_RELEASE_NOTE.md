# 公开仓库说明（quicklab）

本目录是离线课堂复核包 `quicklab.zip` 的公开版本，保留 `lab.py`、`lab.ipynb`、`results.txt`、`test_lab.py`、`export_npz.py`、`prefix.csv`、`density.csv`、`README.md`、`SOURCES.md` 与 `SHA256SUMS`。

## 未收录的文件：`forecast.npz`

- 原离线包中的 `forecast.npz`（4,179,715 字节）含 9 个模型 × 3 个种子 × 3 个时效、覆盖 2023-01-03 11Z 至 2024-12-31 23Z 的 **1,416,042 个逐时预报值**及连续 Dst 标签，可反推完整测试期历史 Dst 序列，属于本仓库合规红线排除的逐时派生大表。
- 因此本目录**不包含** `forecast.npz`；`lab.py`、`lab.ipynb`、`test_lab.py` 在运行前需要该文件。`SHA256SUMS` 保留原始指纹（含 `forecast.npz` 一行），便于从离线包取回后核对。
- 只看预期读数：直接打开 `results.txt`；或阅读 `README.md` 的「核对答案」与 `docs/课堂复核说明.md`。

## 如何离线运行

1. 向课程研究团队索取离线包 `quicklab.zip`（或其中的 `forecast.npz`）。
2. 将 `forecast.npz` 放入本目录（与 `lab.py` 同级）。
3. 在本目录执行（Python 3.9+、NumPy 1.22+，无需联网、浏览器或 GPU）：

```sh
python3 -B lab.py
python3 -B test_lab.py
```

或在 Jupyter 中打开 `lab.ipynb`，把工作目录设为该文件所在目录后顺序运行。

## 数据边界

`forecast.npz` 与 `prefix.csv` 可还原 2023–2024 年历史 Dst 指数，仅供非商业课程教学与复核；请保留 `SOURCES.md` 中的 WDC Edinburgh、INTERMAGNET、京都 WDC、NASA SPDF 致谢，不要再分发原始台站序列。详见仓库根目录 `DATA_AND_ACKNOWLEDGEMENTS.md`。
