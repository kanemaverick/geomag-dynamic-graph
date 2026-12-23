# 数据来源、致谢与使用边界（DATA AND ACKNOWLEDGEMENTS）

本文件汇总本仓库涉及的全部观测与资料来源、必须保留的致谢、许可与再利用边界，以及本仓库的收录/不收录清单。论文与补充材料（S10、S11）中的对应条款与本文件一致；如两者表述有差异，以各数据中心的官方条款为准。

## 1. 资料与许可一览

| 资料 | 用途 | 来源 / 引用 | 使用边界 |
|---|---|---|---|
| WDC Edinburgh 小时均值（68 站） | 主实验地面磁场网络（2012–2024） | World Data Centre for Geomagnetism (Edinburgh)，BGS 运营；<https://wdc.bgs.ac.uk/usage> | 科研可无限制使用；商业用途须联系各台站运营机构；须致谢 WDC 与 68 站运营机构及 INTERMAGNET |
| NASA SPDF OMNI2 小时档 | 太阳风、IMF Bz、Dst（经 OMNI2 分发） | NASA/GSFC SPDF OMNIWeb；Papitashvili & King (2020), <https://doi.org/10.48322/1shr-ht18> | 须致谢 NASA/GSFC SPDF 与 OMNIWeb 团队 |
| 京都 Dst 指数 | 预报目标与事件定义 | World Data Center for Geomagnetism, Kyoto；Nose et al. (2015), <https://doi.org/10.17593/14515-74000> | 2012–2020 Final，2021–2024 Provisional；引用京都中心与供数台站 |
| SuperMAG / BAS v2.0 极区观测 | 极区 Dst、AE 独立回放（1997–2008、2005） | 英国南极调查局 BAS v2.0，<https://doi.org/10.5285/4013dcb3-5151-44ae-9bae-885943139600> | 按开放政府许可 3.0 引用；须保留 SuperMAG 台网与 BAS 致谢 |
| SuperMAG SML → SOPHIE 目录 | 亚暴事件（2006–2008）与 2022 亚暴检验 | UCL EPT80 v1 SOPHIE 目录，<https://doi.org/10.5522/04/25671921.v1> | 派生数据按 CC BY-NC-SA 4.0 |
| 密歇根大学 Deep Blue 动压脉冲事件 | 37 次北向 IMF 动压脉冲对照（pulse 模块） | Vidal-Luengo & Moldwin (2021)，<https://doi.org/10.7302/keks-rg16> | CC BY-NC 4.0；仅非商业研究 |
| Natural Earth 1:110m 陆地 | 地图底图 | <https://www.naturalearthdata.com/> | Public Domain（CC0 等效） |
| 参考文献元数据 | `paper/references/` | 42 条主文文献 + 1 条补充引文 | 按原文献版权引用 |

## 2. 68 个 WDC Edinburgh 入选台站与运营机构

| IAGA | 台站名称 | 地理纬度 (°) | 地理经度 (°) | 偶极磁纬 (°) | INTERMAGNET | 运营机构 / 官方致谢对象 |
| --- | --- | ---: | ---: | ---: | :---: | --- |
| `ABG` | Alibag | 18.638 | 72.872 | 10.81 | Yes | Indian Institute of Geomagnetism, Bombay / Indian Institute of Geomagnetism (India (IN)) |
| `ABK` | Abisko | 68.358 | 18.823 | 66.26 | Yes | Geological Survey of Sweden (SGU) / Geological Survey of Sweden (Sweden (SE)) |
| `AIA` | Faraday Islands (Argentine Island) - Akademik Vernadsky base | -65.245 | -64.258 | -55.91 | Yes | 1) British Antarctic Survey (Before Feb 96)   2) Ukrainian Antartic Center,Institute of Geophysics  Academy of Sciences of the Ukraine (After Feb 96) / National Antarctic Scientific Center of Ukraine (Ukraine (UA)) |
| `ASC` | Ascension Island | -7.950 | -14.380 | -2.94 | Yes | British Geological Survey |
| `ASP` | Alice Springs | -23.762 | 133.883 | -32.10 | Yes | Australian Geological Survey Organisation / Geoscience Australia (Australia (AU)) |
| `BDV` | Budkov | 49.080 | 14.020 | 48.73 | Yes | Geophysical Institute, Academy of Sciences of the Czech Republic, Prague / Geophysical Institute, Academy of Sciences of the Czech Republic (Czechia (CZ)) |
| `BMT` | Beijing Ming Tombs | 40.300 | 116.200 | 30.99 | Yes | Chinese Academy of Sciences, Institute of Geophysics, Beijing, China |
| `BOU` | Boulder | 40.140 | -105.233 | 47.85 | Yes | U.S. Geological Survey / United States Geological Survey (United States of America (US)) |
| `BRW` | Barrow | 71.320 | -156.620 | 70.07 | Yes | U.S. Geological Survey / United States Geological Survey (United States of America (US)) |
| `BSL` | Stennis Space Center (Bay St. Louis) | 30.350 | -89.640 | 39.30 | Yes | U.S. Geological Survey / United States Geological Survey (United States of America (US)) |
| `CBB` | Cambridge Bay | 69.123 | -105.031 | 76.17 | Yes | Geological Survey of Canada |
| `CBI` | Chichijima | 27.096 | 142.185 | 19.26 | No | Kakioka Magnetic Observatory, Japan Meteorological Agency  http://www.kakioka-jma.go.jp/en/index.html |
| `CKI` | Cocos (Keeling) Islands | -12.188 | 96.834 | -21.43 | Yes | Geoscience Australia (Australia (AU)) |
| `CLF` | Chambon-la-Foret | 48.025 | 2.260 | 49.63 | Yes | Institute de Physique du Globe de Paris / Institut de Physique du Globe de Paris (France (FR)) |
| `CNB` | Canberra | -35.320 | 149.360 | -42.02 | Yes | Australian Geological Survey Organisation / Geoscience Australia (Australia (AU)) |
| `CSY` | Casey Station | -66.283 | 110.533 | -75.67 | Yes | Antarctic Division, Tasmania, Australia / Geoscience Australia (Australia (AU)) |
| `CTA` | Charters Towers | -20.090 | 146.264 | -27.28 | Yes | Australian Geological Survey Organisation / Geoscience Australia (Australia (AU)) |
| `ESK` | Eskdalemuir | 55.314 | -3.206 | 57.55 | Yes | British Geological Survey |
| `EYR` | Eyrewell | -43.474 | 172.393 | -46.78 | Yes | Institute of Geological  Nuclear Sciences Ltd, Wellington, New Zealand / Institute of Geological and Nuclear Sciences Limited (New Zealand (NZ)) |
| `FCC` | Fort Churchill | 58.759 | -94.088 | 67.29 | Yes | Geological Survey of Canada |
| `FRD` | Fredericksburg | 38.210 | -77.367 | 47.58 | Yes | U.S. Geological Survey / United States Geological Survey (United States of America (US)) |
| `FRN` | Fresno | 37.090 | -119.720 | 43.14 | Yes | U.S. Geological Survey / United States Geological Survey (United States of America (US)) |
| `FUQ` | Fuquene | 5.470 | -73.737 | 14.88 | No | Instituto Geografico 'Agustin Codazzi', Bogota, Colombia |
| `GAN` | Gan International Airport | -0.695 | 73.154 | -8.47 | Yes | ETH Zürich, Institut für Geophysik (Switzerland (CH)) |
| `GDH` | Qeqertarsuaq (Godhavn) | 69.252 | -53.533 | 77.76 | Yes | Remote Sensing and Geomagnetism, Danish Meteorological Institute / DTU Space, National Space Institute, Technical University of Denmark (Denmark (DK)) |
| `GNG` | Gingin | -31.356 | 115.715 | -40.65 | Yes | Geoscience Australia (Australia (AU)) |
| `GUA` | Guam | 13.590 | 144.870 | 6.07 | Yes | U.S. Geological Survey / United States Geological Survey (United States of America (US)) |
| `GUI` | Guimar | 28.321 | -16.441 | 33.23 | Yes | Instituto Geografico Nacional  Servicio de Geomagnetismo  Spain / Instituto Geografico Nacional (Spain (ES)) |
| `HBK` | Hartebeesthoek | -25.880 | 27.710 | -27.20 | Yes | South African National Space Agency (SANSA) Space Science (SSS). Permission must be obtained for commercial use. / South African National Space Agency (South Africa (ZA)) |
| `HRN` | Hornsund | 77.000 | 15.550 | 74.24 | Yes | Institute of Geophysics Polish Academy of Sciences |
| `HUA` | Huancayo | -12.050 | -75.330 | -2.65 | Yes | Instituto Geofisico del Peru / Instituto Geofisico del Perú (Peru (PE)) |
| `IQA` | Iqaluit | 63.753 | -68.518 | 73.13 | Yes | Geological Survey of Canada |
| `IRT` | Irkutsk (Patrony) | 52.170 | 104.450 | 42.77 | Yes | Institute of Solar-Terrestrial Physics  Irkutsk,Russia |
| `IZN` | Iznik | 40.500 | 29.720 | 37.88 | Yes | Iznik  Geomagnetic Observatory, Bogazici University Kandilli Observatory and E.R.I / Earthquake Research Institute (Turkey (TR)) |
| `KDU` | Kakadu | -12.690 | 132.470 | -21.17 | Yes | Australian Geological Survey Organisation / Geoscience Australia (Australia (AU)) |
| `KEP` | King Edward Point | -54.282 | -36.493 | -46.38 | Yes | British Geological Survey |
| `KNY` | Kanoya | 31.420 | 130.880 | 22.73 | Yes | Kakioka Magnetic Observatory, Japan Meteorological Agency  http://www.kakioka-jma.go.jp/en/index.html / Japan Meterological Agency (Japan (JP)) |
| `KNZ` | Kanozan | 35.256 | 139.956 | 27.20 | No | GeoSpatial Information Authority of Japan  http://www.gsi.go.jp/ENGLISH/index.html |
| `KOU` | Kourou | 5.210 | -52.730 | 14.04 | Yes | Institute de Physique du Globe de Paris / Institut de Physique du Globe de Paris (France (FR)) |
| `LRM` | Learmonth | -22.220 | 114.100 | -31.56 | Yes | Australian Geological Survey Organisation / Geoscience Australia (Australia (AU)) |
| `LRV` | Leirvogur | 64.183 | -21.700 | 68.89 | No | Science Institute, University of Iceland |
| `LSA` | Lhasa | 29.633 | 91.033 | 20.57 | No | State Seismological Bureau, Beijing, China |
| `MAW` | Mawson | -67.600 | 62.880 | -73.06 | Yes | Australian Geological Survey Organisation / Geoscience Australia (Australia (AU)) |
| `MCQ` | Macquarie Island | -54.500 | 158.950 | -59.55 | Yes | Australian Geological Survey Organisation / Geoscience Australia (Australia (AU)) |
| `MEA` | Meanook | 54.616 | -113.347 | 61.18 | Yes | Geological Survey of Canada |
| `MMB` | Memambetsu | 43.910 | 144.190 | 36.15 | Yes | Kakioka Magnetic Observatory, Japan Meteorological Agency  http://www.kakioka-jma.go.jp/en/index.html / Japan Meterological Agency (Japan (JP)) |
| `MOS` | Krasnaya Pakhra (Moscow) | 55.467 | 37.317 | 51.35 | No |  |
| `NVS` | Novosibirsk (Klyuchi) | 54.850 | 83.230 | 46.11 | Yes | The Trofimuk Institute of Petroleum Geology and Geophysics, Siberian Branch of the Russian Academy of Sciences (None) |
| `PET` | Paratunka (Petropavlovsk) | 52.971 | 158.248 | 46.51 | Yes | Russian Academy of Sciences,Far Eastern Branch / Institute of Cosmophysical Researches and Radio Wave Propagation-RAS (Russian Federation (RU)) |
| `PIL` | Pilar | -31.667 | -63.881 | -22.36 | Yes | Servicio Meteorologico Nacional, Centro de Geophysica, Argentina / Servicio Meteorológico Nacional (Argentina (AR)) |
| `PPT` | Pamatai (Papeete) | -17.567 | -149.574 | -15.21 | Yes | Institut de physique du globe de Paris (IPGP) / Institut de Physique du Globe de Paris (France (FR)) |
| `PST` | Port Stanley | -51.700 | -57.890 | -42.55 | Yes | British Geological Survey |
| `SBA` | Scott Base | -77.829 | 166.671 | -79.09 | Yes | Institute of Geological  Nuclear Sciences Ltd, Wellington, New Zealand / Institute of Geological and Nuclear Sciences Limited (New Zealand (NZ)) |
| `SBL` | Sable Island | 43.932 | -60.010 | 53.07 | Yes | The results presented in this paper rely on the data collected at Sable Island observatory, operated by the British Geological Survey and Sable Offshore Energy with support from Sperry Drilling Services, Halliburton.*** IMPORTANT ***These data may not be used for commercial purposes without the express permission of the British Geological Survey. / British Geological Survey (United Kingdom of Great Britain and N Ireland (GB)) |
| `SFS` | San Fernando | 36.667 | -5.945 | 39.86 | Yes | Real Instituto y Observatorio de la Armada, Seccion de Geofisica / Real Instituto y Observatorio de la Armada (Spain (ES)) |
| `SHE` | Saint Helena | -15.961 | -5.747 | -12.10 | Yes | GFZ Helmholtz Centre for Geosciences (Germany (DE)) |
| `SHU` | Shumagin | 55.350 | -160.460 | 54.60 | Yes | U.S. Geological Survey / United States Geological Survey (United States of America (US)) |
| `SIT` | Sitka | 57.060 | -135.330 | 60.32 | Yes | U.S. Geological Survey / United States Geological Survey (United States of America (US)) |
| `TAM` | Tamanrasset | 22.790 | 5.530 | 24.39 | Yes | Centre de Recherche en Astronomie  Astrophysique et Geophysique, Algeria / Centre de Recherche en Astronomie, Astrophysique et Geophysique (Algeria (DZ)); Institut de Physique du Globe de Paris (France (FR)) |
| `TDC` | Tristan da Cunha | -37.067 | -12.316 | -32.01 | Yes | National Space Institute at the Technical University of Denmark / DTU Space, National Space Institute, Technical University of Denmark (Denmark (DK)); GFZ Helmholtz Centre for Geosciences (Germany (DE)) |
| `THL` | Qaanaaq (Thule) | 77.470 | -69.227 | 86.81 | Yes | Remote Sensing and Geomagnetism, Danish Meteorological Institute / DTU Space, National Space Institute, Technical University of Denmark (Denmark (DK)) |
| `TSU` | Tsumeb | -19.202 | 17.584 | -18.98 | Yes | South African National Space Agency (SANSA) Space Science (SSS). Permission must be obtained for commercial use. / South African National Space Agency (South Africa (ZA)) |
| `TUC` | Tucson | 32.170 | -110.730 | 39.36 | Yes | U.S. Geological Survey / United States Geological Survey (United States of America (US)) |
| `UPS` | Uppsala (Fiby) | 59.903 | 17.353 | 58.59 | Yes | Geological Survey of Sweden (SGU) / Geological Survey of Sweden (Sweden (SE)) |
| `VIC` | Victoria | 48.520 | -123.420 | 53.87 | Yes | Geological Survey of Canada |
| `VNA` | Neumayer Station III | -70.683 | -8.282 | -65.18 | Yes | Alfred-Wegener-Institute   for Polar Marine Research  Bremerhaven, Germany / Alfred-Wegener-Institute, Helmholtz Centre for Polar and Marine Research (Germany (DE)); GFZ Helmholtz Centre for Geosciences (Germany (DE)) |
| `VSS` | Vassouras | -22.400 | -43.650 | -14.11 | Yes | CNPq - Observatorio Nacional, Rio de Janeiro, Brazil / Observatorio Nacional (Brazil (BR)); GFZ Helmholtz Centre for Geosciences (Germany (DE)) |
| `WMQ` | Urumqi | 43.810 | 87.710 | 34.88 | Yes | State Seismological Bureau, Beijing, China / China Earthquake Administration (China (CN)) |


## 3. 极区与附录实验的数据来源

- **BAS v2.0（英国南极调查局）**：极区台站分箱观测，来自 Shore、Freeman 和 Gjerloev 的 BAS v2.0（<https://doi.org/10.5285/4013dcb3-5151-44ae-9bae-885943139600>），与 NASA SPDF OMNI2 小时档配合，用于 `src/polar`、`src/basdata`、`src/replay`、`src/replication`、`src/substorm`、`src/aecheck`、`src/polar5`、`src/state`、`src/state2`。原始五分钟/小时档不随仓库分发，重建方式见 `src/basdata/README.md`。
- **SuperMAG / SOPHIE 亚暴目录**：`src/substorm` 与 `src/polar5` 使用 UCL EPT80 v1 SOPHIE 目录（<https://doi.org/10.5522/04/25671921.v1>）与 SuperMAG SML 派生事件；派生数据按 CC BY-NC-SA 4.0 标注。
- **密歇根大学 Deep Blue 动压脉冲事件档**：`src/pulse` 使用 Vidal-Luengo & Moldwin (2021) 归档（DOI `10.7302/keks-rg16`）的 37 次北向 IMF 动压脉冲事件 SuperMAG 逐分钟台站数据；该档采用 CC BY-NC 4.0，仅限非商业研究。
- **SuperMAG 台网**：须保留 SuperMAG 及其协作台网的致谢；本仓库不分发任何 SuperMAG 原始序列。主实验的 WDC Edinburgh 台站数据**不是** SuperMAG 数据产品，论文与代码均严格区分，不得把 WDC 称作 SuperMAG。

## 4. 地图底图与插图许可

- 底图：Natural Earth 1:110m Physical Vectors — Land Polygons（`ne_110m_land.geojson`，公有领域）。本仓库 `src/data/ne_110m_land.geojson` 与 `paper/typst-source/review/land.geojson` 为同一公有领域数据；坐标 WGS84，仅表示海陆轮廓，未赋予政治边界含义。
- `figures/` 的 29 幅插图与 `slides/`、`paper/` 中的图表由本课题组基于上述资料绘制，仅供非商业课程教学与复核；对原始观测做过筛选、变化量计算、配对、聚合或训练后推断，不授予第三方资料新的使用权。
- 论文、补充材料、两页摘要、答辩备忘、课件与交互图的致谢条款同样适用于本仓库中的图表和演示材料。

## 5. 本仓库的收录与不收录清单

**收录（合规）**

- 论文 PDF / DOCX 及 Typst、Word 排版源稿与制图数据；参考文献元数据；13 页课件、同版 PDF、逐页讲稿与课件源码；29 幅插图（矢量 PDF + 300 dpi PNG）；离线交互图及其 2024 年 5 月窗口（144 个验证末时）派生数据。
- 26 个分析与审计模块的代码、单元测试、说明与**汇总指标表**（RMSE/MAE/Pearson r/技能、POD/FAR/CSI、事件表、预警台账、配对区间、覆盖率与 QC 汇总、核验 CSV）。
- 核验与审计文档：`docs/` 下的复核记录、Word 与课件核验记录、离线复算日志、截止时刻复验脚本与结果、数据审计报告与交付说明。

**不收录（合规红线，均可在离线复现包或原始数据中心获取）**

- 原始地磁台站观测：`hourly.npz`（75.46 MB）、`hourly_qc.npz`、`hourly_2025.npz`、WDC 原始 CSV/ZIP、`omni.npz`、BAS 归档与 `polar.npz`、Deep Blue 原始分钟表、SOPHIE 原始目录、`ne_110m_land` 以外的原始底图数据。
- 可重建完整历史 Dst/AE 序列的逐时派生表：`predictions_test.csv.gz`、`*_ensemble_errors.csv.gz`、`physics/hourly_topology_2020_2024.csv.gz`、`short/predictions_delta_all_seeds.csv`、`audit/abg_deltas.csv`、各模块 `*.npz` 逐时误差与矩数组、模型权重（`offline_dst.zip`、`extension_weights.zip`、`polar/outputs/weights` 等）。
- 嵌套压缩包：`evidence-full.zip`（170,342,860 B）、`evidence-part-01~04.zip`（各 < 45 MB）、`地磁研究_教师评阅包.zip`、`地磁研究_答辩与源文件.zip`、`quicklab.zip`（含 `forecast.npz`）。
- 商业字体二进制（`.ttf/.otf/.ttc/.woff/.woff2`）：论文与课件源稿仅引用本机字体（Songti SC、PingFang SC、Helvetica Neue、STIX Two Text/Math 等）。
- 密钥、令牌、密码与本机绝对路径。

## 6. 使用边界

1. **非商业课程与科研**：本仓库及配套离线包仅供非商业课程评阅、教学与科研复核。预测误差、事件标签、逐时预测等派生量有时可反推历史指数；原始台站序列不随仓库分发，请勿把本仓库当作开放观测数据库再分发。
2. **保留致谢**：复用任何图表、数值或代码结果时，请保留本文件与论文 S10/S11 中的 WDC Edinburgh、INTERMAGNET、京都 WDC、NASA SPDF、SuperMAG 及协作台网、BAS、密歇根大学 Deep Blue、UCL SOPHIE 与各台站运营机构的致谢。
3. **实时预警**：所有预报均为档案回放，假设小时结束后观测立即可用；正式实时预警还需逐项验证原始数据到达时延、基线算法与指数修订。
4. **跨目标比较**：Dst 与 AE 量级不同，不可按误差绝对值跨目标排名；WDC 与 SuperMAG 两套 68 站网络空间范围、年份与细节不同，亦不可混用。
5. **代码许可**：仓库代码尚未指定开源许可证，默认保留所有权利；如需对外开源，请小组商定后添加 `LICENSE` 并同步更新本节。

