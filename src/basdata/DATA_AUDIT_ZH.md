# 北极区分箱观测与 OMNI2 小时档核验

**适用范围为历史复演。** 1997 至 2008 年共 105,192 个连续 UTC 小时，固定 68 个贡献站。BAS 给出按最近站代表格心的等效磁扰动。每个时刻只保留该格的一个贡献站，站码相同也可能跨格。站时缺失包含未入选最近站的情况，不能解释成台站停机。未用 WDC 地面时间序列，未加入 EOF 重建、插值、去均值、裁剪、标准化或预测。

## 归档和时间

采用 [Shore、Freeman、Gjerloev 2017，BAS/PDC v2.0](https://doi.org/10.5285/4013dcb3-5151-44ae-9bae-885943139600)，[目录及变量说明](https://data.bas.ac.uk/full-record.php?id=GB/NERC/BAS/PDC/00935)说明 v2 修正穿过磁午夜的分箱缺采。仅取 EOF 前、未去格内时间均值的八类数组。单连接 HTTP 200，压缩档 2,319,910,392 字节。流式读至 EOF 同时核对 CRC32 0f78d352、ISIZE 3,869,485,151（原长模 2³²）与 HDF5 超级块长度 12,459,419,743。压缩档及展开档 SHA-256 见 bas_source.json，均为实算指纹，未取得发布方签名或独立 SHA-256。展开档读前再次验算。

* NETCDF4_CLASSIC，144 个月 × 8 变量。Python 读取形状为列数 × 记录数，S1 站码为 3 × 行，时间为 6 × 行（年、月、日、时、分、秒），其余均为 1 × 行。逐月核验尺寸、类型和代码。CY0 等数字是代码的一部分。
* 每个月含前后各一天。1 起算 indices 减一后整除 559 得从前置日 00:00 起的五分钟槽号，余数为格号。全档逐行与日期、时分秒一致，格号与坐标全局一一对应，实际占用 558 个格号。每月索引严格递增。全档 105,339,250 行，未发现同月内同站同时多点、同格同时多点、无效三分量或异常时间。检查覆盖掩码、非有限值、分量极值及格式，但不能排除有限的仪器误差。
* 143 处相邻交界中，109 处重叠两天的内容摘要相同。余 34 处只有一侧存在的站时分左 16,305、右 16,048。共有的 1,571,596 个站时格号与三分量完全相同。比较前已将索引换成共同的两天内槽号。全程按公历月归属，不从邻月补录，剔除前置 3,233,550、后置 3,242,558 行，留下 98,863,142 行，覆盖 1,262,304 个五分钟时刻。逐月结果见 bas_monthly.csv 和 different_overlaps.csv。
* [Shore 等 2017，§2](https://doi.org/10.1002/2016JA023682)描述先合并连续五个一分钟值，缺一个则不纳入，取最近站后每格仅一站。实际标签均为每小时第 02、07、…、57 分，秒恒为 0。按五个分钟标号的中间点解释，02 对应 00–04，57 对应 55–59。源档未给独立的区间端点字段，此项为文件结构与文献支持的约定，无法逆验一分钟原始记录。
* 三分量共享行、站码、时间与坐标。[Shore 等 2017](https://nora.nerc.ac.uk/id/eprint/515104/1/Shore_et_al-2017-Journal_of_Geophysical_Research__Space_Physics.pdf#page=4)说明 r 向上、θ 近南、φ 近东，水平基略不正交。输出 N = −θ，E = φ，Z = −r，单位 nT。每站每小时至少 8 个不同完整槽才取三分量算术均值，否则三者和小时 MLT 都为 NaN。保留 0–12 槽计数。
* [12 年分箱研究](https://doi.org/10.1002/2017JA024420)沿用 SuperMAG 年基线处理。[Gjerloev 2012，第 32 段](https://doi.org/10.1029/2012JA017683)用全年观测估计基线，历史处理可能用到当时尚不可见的观测。另有站点筛查、资料修订及 OMNI 到达时刻平移。即使下游按时间切分，也不能据此声称实时可用性。早期单月论文列出的剔除例子包括 DMH 和 PIN，12 年归档确有这两个贡献码。本研究保留实际记录，并未将单月示例名单外推为新的全期筛选规则。

## 站点与覆盖

按 [京都 AE 站表](https://wdc.kugi.kyoto-u.ac.jp/aedir/ae2/AEObs.html)及 [2009 data book 表 1](https://wdc.kugi.kyoto-u.ac.jp/wdc/pdf/indexplot/AE-ASY-Wp-SYM_2009.pdf#page=6)，预先排除现职和替代站，179 个贡献码中实际排除 ABK BRW CCS CMO DIK FCC LRV NAQ PBK PBQ TIK YKC，未见 CWE GWR SNK 或 Dst 四站 HER HON KAK SJG。[旧表](https://wdc.kugi.kyoto-u.ac.jp/wdc/pdf/indexplot/22%20Auroral%20electrojet%20Indices%20%28AE%29%20for%20July-December%201987.pdf#page=8)中的 GWC、YEK、NAS 也未出现。三字码排查不能保证排除所有异名同址或共享仪器。只在训练段 125 个有合格小时的候选中按小时数降序、站码升序取 68 个，截止第 68 名为 28,354 小时（40.43%）。排序和坐标在 2004 年 12 月后冻结。

|期间|小时|合格站时|覆盖率|有值站数|逐小时站数 最小 / 中位 / 最大|八个 OMNI 量均有效的小时|
|---|---:|---:|---:|---:|---:|---:|
|训练 1997–2004|70,128|3,817,793|80.06%|68|41 / 54 / 64|66,068|
|验证 2005|8,760|419,788|70.47%|54|39 / 48 / 53|8,731|
|测试 2006–2008|26,304|1,170,299|65.43%|59|29 / 45 / 51|26,162|

测试期整段无合格小时的代码为 ALE BOR CHC EKP FHB GHC GML JAN LOZ，未调整站列。station_coverage.csv 列出全部站码、去留原因、年度小时数和入选站的训练坐标。split_coverage.csv 提供分年与分段的槽数直方图。

经度为 QD 磁地方时方向，范围约 0.290° 至 359.816°。按 0° 对应磁午夜，以经度除 15 得 MLT 小时。小时 MLT 为合格槽等权圆均值。每个训练期合格小时内的完整槽各投一票，取 90°−余纬的中位数，取格心经度减 15°×标签 UT 小时的圆均角和平均合向量长度，后者最小 0.961。静态角仅是时差代理。实际 MLT 与供站状态一起产生，不能作为事前已知的未来输入。无观测时可从训练偏移与指定 UT 估算，并单独注明。

另从 [BGS 历史台址元数据](https://wdcapi.bgs.ac.uk/metadata/observatory-metadata?historical_instruments=false)查得训练中期 2001-01-01 同码、唯一有效北半球地点 28 个。见 geographic_candidates.csv，仅供核查，未参与建档。SuperMAG 部分站码为自定义，未验证全部跨库身份，不把时差角或分箱坐标当作地理位置。感谢数据提供台站、British Geological Survey 与 WDC for Geomagnetism, Edinburgh，参见[元数据使用说明](https://wdc.bgs.ac.uk/usage)。

## OMNI2 和接口

按 [SPDF 原始字段说明](https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text) 和 [OMNIWeb 字段及版本](https://omniweb.gsfc.nasa.gov/html/ow_data.html)逐年检查 327 字符、55 列、1–3 列年份/年积日/小时与 0–23 时连续时间轴逐行一致。独立按列再读全部 841,536 个物理量，数值与 NaN 掩码一致。全期 Dst 为 final、AE/AL/AU 为 provisional。每小时 AE 与 AU−AL 的差绝对值最大为 1 nT，符合分别舍入；不替换原值。

|键|列号（从 1 起）|量纲|填充值|缺测小时|
|---|---:|---|---:|---:|
|bz|17，GSM|nT|999.9|149|
|speed|25|km/s|9999|307|
|density|24|cm⁻³|999.9|4,218|
|pressure|29|nPa|99.99|4,218|
|dst|41|nT|99999|0|
|ae|42|nT|9999|0|
|al|53|nT|99999|0|
|au|54|nT|99999|0|

各年缺测与极值见 omni_yearly.csv，URL 与 SHA-256 见 omni_sources.json。两档均可用 np.load(..., allow_pickle=False) 读取，只保留在数据工作区。以 UTC 区间左端标时，均值须等区间结束才完整。详见 interface.json、interface5.json 和 verification.json。

* processed/polar.npz，SHA-256 为 630759f6022bf39c92106fdea237db66a608a2585194594e4459f5ee584c4af2。time 为 datetime64[h]，code 和 codes 为相同的 U3 站码，B 形状 (105192,68,3)，count 和 mlt 形状 (105192,68)，mlat、mlt_offset_deg、mlt_offset_strength 长度 68。八个 OMNI 量各长 105192。count 为 uint8，其余物理量为 float64。回读覆盖 10 个边界时刻 × 68 站，463 个有效站时和 217 个缺测站时全部通过。
* processed/polar5.npz，SHA-256 为 46fbc3b51ab1cbc9cc5d6f6f5ae796013cebc3772f41ee08f85d9d21d9ecb26c。2006–08 共 315,648 个左端时刻 time 为 datetime64[m]，code 为相同站序，N 和 mlt 均为 (315648,68) float64，缺测 NaN。独立保留 13,975,036 个有效站槽，其中 321,651 个落在未满 8 槽的小时。全 1,788,672 站时回聚合计数、掩码与 N 完全一致，MLT 圆周最大误差小于 9×10⁻¹⁵ 小时。

## 许可与致谢

BAS 数据集由 Shore, R., Freeman, M. 与 Gjerloev, J. 提供，Polar Data Centre, British Antarctic Survey, Natural Environment Research Council，版本 2.0。[OGL v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) 适用于上述 BAS 发布资料。Contains public sector information licensed under the Open Government Licence v3.0. 本文做了分箱归站、方向变换、选站和时间聚合。感谢 SuperMAG 协作网络和各地面观测站，参见 [SuperMAG 致谢说明](https://supermag.jhuapl.edu/info/?page=acknowledgement)。感谢 NASA/GSFC Space Physics Data Facility 及 OMNI 团队、各航天器数据提供者、京都大学 WDC for Geomagnetism 和指数贡献台站。BAS 许可不延伸至其他来源。
