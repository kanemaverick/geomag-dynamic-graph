# 2025 年低覆盖独立资料审计

本次仅构建资料和检查质量。2025 独立日历段采用事后发布资料，适用于冻结方案的历史回报。没有重选站点、拟合模型、调整阈值或回写原结果。证据目录不含原料和年档。

## 核心结果

| 范围 | 审计结果 |
|---|---|
| 68 个固定站 | 实际请求全部 68 站。15 站各返回 12 个月，53 站明确返回无资料，原位保留全 NaN |
| 8760 小时 | 129590 / 595680 站时三分量齐全，覆盖率 21.755%。在 15 个有档站内为 98.623% |
| 每时可用站数 | 13 站共 34 小时，14 站共 1742 小时，15 站共 6984 小时，平均 14.793 站 |
| Dst | 8760 小时全有效。京都 365 日均为暂定版，逐时与 OMNI2 一致。最低 −217 nT，首次于 11 月 12 日 04 UTC |
| 年内完整发布窗 | 8698 个，1 月 3 日 11 UTC 至 12 月 31 日 20 UTC。没有因当前或未来 Dst 缺失排除的行 |
| 年内首次越线 | −50 nT 共 32 次，−100 nT 共 6 次，全部具备提前 1、2、3 小时的发布行。另各有 1 次年初历史不足，单列 |
| 站对 | 每个发布时刻有 78 至 105 个可计算相关的站对。3 个时刻无正相关达标边，见下文 |

有资料的站为 CBI、CKI、CLF、CNB、EYR、GNG、HUA、KDU、KNY、LRV、MCQ、MMB、SBL、TDC、TSU。按冻结中心偶极坐标，只有 LRV 的绝对磁纬达到 60°。这批资料支持严重缺站情境下的检验，完整网络的性能仍需另行评估。无资料仅表示该次爱丁堡库的指定查询没有记录，不能推定台站停运。

## 年档接口

`hourly_2025.npz` 共 1,760,455 字节。两端整包 SHA-256 均为 `a92c707479a2c5828e55dc85920d62753c9a8e0be840c0c47223376becda47c8`。参见 [传输核对](reports/transfer.json) 和 [逐数组 SHA-256](reports/arrays.csv)。后者按 C 顺序连续数据字节计算，不含 NPY 头，另列形状和 dtype。

| 键，按归档顺序 | 形状与类型 | 语义 |
|---|---|---|
| time | (8760,) datetime64[h] | UTC 2025-01-01T00 至 2025-12-31T23，左闭右开区间 [t,t+1h) 起点 |
| codes | (68,) U3 | 原 IAGA 站序，排除 HER、HON、KAK、SJG |
| lat, lon, mlat, mlon | 各 (68,) float64 | 地理纬经度、IGRF-13 2020.0 中心偶极纬经度，度 |
| B | (8760,68,3) float64 | 绝对场北 X、东 Y、下 Z，nT |
| dst, bz | 各 (8760,) float64 | 京都 Dst、GSM 系 IMF Bz，nT |
| speed, density, pressure | 各 (8760,) float64 | 流速 km/s、质子数密度 cm⁻³、动压 nPa |

以 `np.load(..., allow_pickle=False)` 读取。时间随 UTC 解释，数组本身无时区对象。小时观测在该小时结束后才可作为输入。OMNI 已对相关上游航天器资料做传播时移，本次没有二次时移。所有缺测保留格点、按 NaN 表示，无插补。年界不拼接前后年观测。

## 来源与版本

- 采集于 UTC 2026-12-22 18:09 至 18:15。全部 99 个正式 GET 的公开 URL、时刻、状态、响应大小、SHA-256 和可得的 Last-Modified 见 [来源清单](reports/provenance.csv)。最多 3 个并发请求。清单含 68 个年度台站查询、1 份库存、1 个 OMNI2 年档、2 份 NASA 文档、12 个京都月档、2 个方向复核年档和 13 个分钟抽查日。预查和连通性试取未用于构建。
- [WDC Edinburgh 下载指南](https://wdc.bgs.ac.uk/how-to-guide) 说明 UTC 边界、方向和下载方式。固定 `start_dt=2025-01-01`、`end_dt=2026-01-01`、`file_format=csv`、`orientation=original`。53 个空站均为 HTTP 202 且正文明确为 `No data for criteria.`，只有这种组合计入无资料。15 个 HTTP 200 ZIP 均通过 CRC、站码、逐月文件和逐小时检查。与[独立库存](https://wdcapi.bgs.ac.uk/data/data-availability/hour?start_dt=2025-01-01&end_dt=2026-01-01)相符，库存再取与给定预查的 SHA-256 相同。180 个站月质量均为 Definitive。ZIP 头或文件生成日期改变时，可比对 [QC 台账](reports/qc.json) 的 `csv_no_comments_sha256`，其输入为按月排序、去掉注释、保留表头且统一 LF 的 CSV 行。
- [NASA SPDF OMNI2 年档](https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2025.dat) 共 2,873,280 字节，SHA-256 为 `0c1cbad73ad812883a4c1ab49fbe30dda842d65efb89f5c0ea9f3447f9f52a5b`。[年档格式](https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text) 列到第 55 项，[OMNIWeb 总说明](https://omniweb.gsfc.nasa.gov/html/ow_data.html) 第 3 节文字写 56 项。本次实测每行 55 项、327 个 ASCII 字符另加换行。核对年、日序和 0 至 23 时，并用定宽列对原空白分隔解析结果独立复算。所用列和哨值如下。
- [OMNIWeb 第 2 节](https://omniweb.gsfc.nasa.gov/html/ow_data.html) 在下载当日将 2021-01-01 至 2026-10-31 列为 Provisional Dst。核对京都[一月](https://wdc.kugi.kyoto-u.ac.jp/dst_provisional/202501/index.html)至[十二月](https://wdc.kugi.kyoto-u.ac.jp/dst_provisional/202512/index.html)全部月档，按[京都定宽格式](https://wdc.kugi.kyoto-u.ac.jp/dstae/format/dstformat.html)和[版本说明](https://wdc.kugi.kyoto-u.ac.jp/hapi/formats)解析 120 字节日记录。第 11 至 14 列均为 PPX1，其中第 14 列 1 表示暂定，基值均为零，第 21 至 116 列 24 个值依次映射至 UTC 00 至 23 时，排除日均列。OMNI2 保持标签来源，京都仅供复核。后续版本可能修订。

| 变量 | 列号，从 1 起 | 哨值 | 有效小时 | 缺失小时 | 最长连续缺失 | 值域 |
|---|---:|---:|---:|---:|---:|---|
| dst | 41 | 99999 | 8760 | 0 | 0 | −217 至 58 |
| bz | 17 | 999.9 | 8712 | 48 | 9 | −32.6 至 17.8 |
| speed | 25 | 9999 | 8699 | 61 | 10 | 281 至 1092 |
| density | 24 | 999.9 | 8699 | 61 | 10 | 0.1 至 70.3 |
| pressure | 29 | 99.99 | 8699 | 61 | 10 | 0.05 至 32.34 |

五项同时有效 8687 小时，缺少任一项的 73 小时仍保留。

## 质控和缺口

1. [冻结参考](reference.json)保存原站序、坐标、原文件散列和 68 站各自的 XYZ 与总场 F 中位数。仅从原未质控年档的 2012–2021 训练段截取 87672 小时，在三分量齐全且通过 QC-1 的样本上分别求中位数。MOS 参考有效 64267 小时，XYZ 为 16738.2、3219.6、49854.9 nT，F 为 52689.40717108136 nT。MOS 在 2025 年无资料。2025 年统计只用于事后诊断。
2. 复用原解析器。156 个 XYZF 站月直接取三分量。CBI、LRV 的 24 个 HDZF 站月以度为单位将 D 转成弧度，再求 X = H cos D、Y = H sin D。另取两站全年服务端 XYZF 对照，分量有效掩码相同，最大绝对差小于 0.05 nT。空值、非数、非有限值、原规则哨值 99999、999999、88888、−99999、−999999 及绝对值达到 80000 nT 的场分量设为 NaN，角度越出 ±360° 也设为 NaN。H 或 D 缺失时 X、Y 均缺。
3. 对完整向量，QC-1 屏蔽 F 不在闭区间 [18000,75000] nT 的站时。QC-2 对剩余完整向量，若 F 或任一分量相对原训练中位数的绝对偏差严格超过门限，屏蔽该站时三分量。绝对磁纬低于 60° 取 2000 nT，其余取 3500 nT。两个阶段各新增屏蔽 0 站时。计算掩码不使用 Dst 或未来观测。
4. 三分量均有限才计入站时覆盖。53 站缺 464280 站时，另 15 站有 1810 个不完整站时，合计缺 466090 站时。后者含 1799 个全缺和 EYR 的 11 个仅缺 Z 的站时，原始分量缺测标记共 5408 个。KDU、TSU、TDC 分别缺 653、611、414 小时。最长连续缺口为 TDC 的 405 小时，从 9 月 1 日 19 UTC 至 9 月 18 日 15 UTC。
5. 129590 个完整站时均可核对 F，偏差超过 50 nT 的数量为零。部分 F 由矢量导出，此项只能检查内部一致性。[异常审计](reports/anomalies.json)按原规则记录全量分量跳变、孤立反向尖峰、低磁纬静时 24 小时阶跃和 72 小时阶跃。仅 LRV 在 11 月 12 日 01 UTC 的 X 一小时变化达到 −1107.42 nT，独立由该站当日分钟 XYZF 聚合复算的变化量与其相差 1.09 nT。无孤立尖峰及阶跃候选，未据此调整掩码。

逐站月表见 [stations.csv](reports/stations.csv)，全网月表见 [monthly_coverage.csv](reports/monthly_coverage.csv)，小时掩码汇总见 [hourly_coverage.csv](reports/hourly_coverage.csv)。[gaps.csv](reports/gaps.csv) 给出连续缺口起止时刻，首尾均计入。站码指 XYZ 不全，EYR 的分量行和 OMNI 联合缺口行有重复范围，应按字段分别使用。

## 对时和越线

- WDC 全部 131400 行都是整点，无半点、越界、异常分钟、重复或冲突。OMNI2 与京都同刻全等。若在共同的 8758 个内部小时上将京都前移或后移 1 小时，两个方向均有 7773 个不相等值。
- [ΔH 与 ΔDst 的滞后相关](reports/lag_check.csv)按年和月给出，比较 ΔDst(t) 与 ΔH(t−1)、ΔH(t)、ΔH(t+1)，三者使用共同有效时刻。13 站全年在零偏移下相关最高。LRV 和 MCQ 在 t−1 较高，此种物理相关本身不足以识别时钟错误。为核查首日和 LRV 大跳变，另抽查 1 月 1 日及每月 12 日的 15 站[分钟值与小时值](reports/minute_check.csv)。仅比较日内 01 至 22 时、60 分钟三分量齐全且前后相邻小时也可用的点。193 / 195 个站日可检验，另有 TSU 1 月 1 日和 TDC 9 月 12 日缺资料。全部 193 个可检验站日在零偏移时的平均绝对误差最小。对 4209 个站时的 XYZ 等权汇总，提前一小时、同刻、延后一小时的误差依次为 12.647、0.046、12.210 nT。没有调整时标。抽查无法排除其他时段局部误标。
- 依冻结规则，发布索引 t 为 59 至 8756，并要求 Dst(t) 和 t+1、t+2、t+3 有限。前 59 小时仅供历史，末 3 小时仅供目标。前 12 小时尚无完整的 12 次一阶差分窗，逐时表站对栏留空。按连续 13 个小时的 H = √(X²+Y²) 算 12 个差分，先取 float32 再用 float64 求共同有限点上的 Pearson 相关。至少 10 个共同点，中心化平方和乘积的平方根须大于 10⁻⁶。无向站对各计一次，排除自环。8748 个完整窗均有有效站对。按原 float32 的 r ≥ 0.7 筛选，7 月 21 日 08 和 10 UTC、12 月 14 日 07 UTC 共 3 个发布时刻无达标正边，均保留。相关计算只用于覆盖审计。
- [首次越线台账](reports/crossings.csv)按阈值分别判定。当前 Dst ≤ 阈值，且年内此前 24 小时均有限、均严格高于该阈值才记 confirmed。全年达到 −50、−100 nT 或更低的小时分别有 551、70 个。1 月 1 日 09 和 12 UTC 首次触及对应阈值，当时只有 9 和 12 小时年内历史，记 left_censored，不计入事件分母。首个可确认事件分别是 1 月 4 日 07 UTC 和 4 月 16 日 14 UTC。pre1、pre2、pre3 仅标明相应提前量有可用发布行，不代表预报命中。

## 复现

保留同级原数据模块的 `../data/scripts`，由脚本按散列核对并只读导入原 `build_hourly.py`、`build_hourly_qc.py` 和 `download_omni.py`。已有 [reference.json](reference.json) 时重建年档无需历史数据。进入本目录，在独立空目录运行以下命令，使用 Python 3.12.13 和 [固定依赖](requirements.txt)。实际环境见 [environment.json](reports/environment.json)。

```sh
set -eu
work=$(mktemp -d)
uv venv --python 3.12.13 "$work/venv"
py="$work/venv/bin/python"
uv pip install --python "$py" -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$py" -B fetch.py --work "$work"
"$py" -B build.py --work "$work"
"$py" -B audit.py --work "$work"
"$py" -B verify.py --work "$work" --expected reports/arrays.csv
```

下载缓存位于新工作目录的 `raw`，年档与 `reports` 也只写入该工作目录。原料可复用，构建拒绝覆盖已存在的年档。若有原始冻结数据模块，可另运行 `"$py" -B freeze.py --data ../data --out "$work/reference_check.json"`，再执行 `cmp reference.json "$work/reference_check.json"`。该可选命令需要原始 `hourly.npz`、`hourly_qc.npz`、`selected_stations.json`，仅提取训练参考与接口，不在证据包中分发原档。

[测试记录](reports/tests.txt)覆盖源文件校验、数组结构、全量独立定宽解析与 CSV 重建、合成阈值边界、全部缺口和越线，以及逐对直接复算的相关计数。上游增补或修订可能导致快照不再一致，脚本会在版本、库存、数组散列或冻结计数不符时报告差异。ZIP 元数据、压缩库或数学库也可能产生字节差异，需逐数组比较后判断。完整数值汇总见 [summary.json](reports/summary.json)。

## 数据致谢

感谢 NASA GSFC SPDF OMNI、京都大学 WDC for Geomagnetism、British Geological Survey 运营的 WDC for Geomagnetism (Edinburgh) 及各台站和数据提供机构。依据 [WDC 使用与致谢规则](https://wdc.bgs.ac.uk/usage)和各站 ZIP 附带的致谢说明列示。课程研究用途，商业使用须联系相应机构。

| 台站 | 数据提供与支持 |
|---|---|
| CBI、KNY、MMB | Kakioka Magnetic Observatory, Japan Meteorological Agency |
| CKI、CNB、GNG、KDU、MCQ | Geoscience Australia，部分档案列 Australian Geological Survey Organisation |
| CLF | Institut de Physique du Globe de Paris |
| EYR | Institute of Geological and Nuclear Sciences, New Zealand |
| HUA | Instituto Geofísico del Perú |
| LRV | Science Institute, University of Iceland |
| SBL | British Geological Survey 与 Sable Offshore Energy 运营，Sperry Drilling Services, Halliburton 支持 |
| TDC | DTU Space, National Space Institute, Technical University of Denmark 及 GFZ Helmholtz Centre for Geosciences |
| TSU | South African National Space Agency, Space Science |
