# 公开来源、致谢与数据边界

## 观测由谁提供

- 感谢英国地质调查局 BGS 运营的 **World Data Centre for Geomagnetism, Edinburgh**、INTERMAGNET、各观测台及下列运营机构。主研究采用 WDC Edinburgh 小时均值，与 SuperMAG 产品分开。见 [数据入口](https://wdc.bgs.ac.uk/how-to-guide) 与 [使用说明](https://wdc.bgs.ac.uk/usage)。
- 感谢 **World Data Center for Geomagnetism, Kyoto**、Kakioka（JMA）、Honolulu 和 San Juan（USGS）、Hermanus（RSA）、Alibag（IIG）等供数台站及 NiCT。Dst 经 OMNI2 汇编，本课 2023—2024 年采用暂定值，后续修订和基线处理可能引入当时尚未知的信息。引用 World Data Center for Geomagnetism, Kyoto, Nose, M., Iyemori, T., Sugiura, M., Kamei, T., Matsuoka, A., Imajo, S. & Kotani, T. (2015), [Geomagnetic Dst index](https://doi.org/10.17593/14515-74000)。见 [京都中心使用条款](https://wdc.kugi.kyoto-u.ac.jp/wdc/Sec3.html) 和 [版本定义](https://wdc.kugi.kyoto-u.ac.jp/wdc/pdf/AEDst_version_def_v4.pdf)。
- 感谢 **NASA GSFC/SPDF**、OMNIWeb、各卫星任务及其科学团队汇编太阳风和行星际磁场小时资料。引用 Papitashvili, N. E. & King, J. H. (2020), [OMNI Hourly Data Set](https://doi.org/10.48322/1shr-ht18)。另见 [OMNI2 资料说明](https://omniweb.gsfc.nasa.gov/html/ow_data.html)。

资料检索于 2026 年 12 月 22 至 23 日。链接只供查阅，程序不会发起网络请求。模型、预报、配对、统计解释与责任归课程研究团队。AI 工具参与程序编写和材料整理，引用时应区分原观测、研究派生量及自己的分析。

## 教学私用

请按来源条款用于非商业课程研究，保留供数机构致谢。包内含历史 Dst 标签，持续性预测等也可还原历史指数。禁止再分发原始台站序列，请勿把本包作为开放观测数据库上传。再利用前请从数据中心获取相应资料并核对条件。本包不授予第三方数据新的许可。

## 从归档到课堂

- `forecast.npz` 来自冻结的 `predictions_test.csv.gz`。原表 9 个模型、3 个种子、17,482 行时标，共 472,014 行。先核对每个时标、四列观测与重复键，再合并完全相同的预测流。预测按整数和十进制小数位数存储，解码后的 1,416,042 个预测与原表按 float64 读取的值逐一相等。连续 Dst 标签保存一次，覆盖 2023-01-03 11Z 至 2024-12-31 23Z 起始的小时。读取时禁用 pickle。
- `prefix.csv` 只取原风险表前 59 个小时的 −50 nT 越线标记，1 表示达到或低于阈值。与主表重合的 Dst 逐小时一致。前缀用于辨认首穿，不加入预测评分。
- `density.csv` 对应原物理表的 `dst50_nonoverlap` 与 `raw_t70_edge_density`。保留 49 个原事件编号及事件、平静两个时段的远窗和近窗均值。训练、区域选站和站对构图不在本次复算范围。
- 构建时逐项对照九模型评分、固定日期分块检验、五月谷值、严格一对一合并台账及密度汇总。下方列出归档文件及其 SHA-256，课堂复算不要求持有这些大表。

持有同版原表者可在解压目录使用下式。第一条只读检查原表哈希及随包 NPZ 的全部数据。第二条另存新文件，要求路径尚不存在。

```sh
python3 -B export_npz.py "原表目录/predictions_test.csv.gz"
python3 -B export_npz.py "原表目录/predictions_test.csv.gz" --output rerun.npz
```

## WDC Edinburgh 的 68 个小时站

以下依据站表及研究附录的供数机构核对，仅列台站代码和致谢对象。MOS 补据 [IZMIRAN 莫斯科地磁台资料](https://www.izmiran.ru/magnetism/magobs/magobs.shtml?LANG=ru)。

|台站代码|运营或供数机构|
|---|---|
| ABG | Indian Institute of Geomagnetism |
| ABK UPS | Geological Survey of Sweden |
| AIA | National Antarctic Scientific Center of Ukraine |
| ASC ESK KEP PST SBL | British Geological Survey |
| ASP CKI CNB CSY CTA GNG KDU LRM MAW MCQ | Geoscience Australia |
| BDV | Geophysical Institute, Czech Academy of Sciences |
| BMT | Chinese Academy of Sciences, Institute of Geophysics, Beijing |
| BOU BRW BSL FRD FRN GUA SHU SIT TUC | United States Geological Survey |
| CBB FCC IQA MEA VIC | Geological Survey of Canada |
| CBI KNY MMB | Japan Meteorological Agency, including Kakioka Magnetic Observatory |
| CLF KOU PPT | Institut de Physique du Globe de Paris (IPGP) |
| EYR SBA | Institute of Geological and Nuclear Sciences Limited, New Zealand |
| FUQ | Instituto Geográfico Agustín Codazzi, Colombia |
| GAN | ETH Zürich, Institut für Geophysik |
| GDH THL | DTU Space, National Space Institute, Technical University of Denmark |
| GUI | Instituto Geográfico Nacional, Spain |
| HBK TSU | South African National Space Agency |
| HRN | Institute of Geophysics, Polish Academy of Sciences |
| HUA | Instituto Geofísico del Perú |
| IRT | Institute of Solar-Terrestrial Physics, Irkutsk |
| IZN | Earthquake Research Institute, Türkiye |
| KNZ | Geospatial Information Authority of Japan |
| LRV | Science Institute, University of Iceland |
| LSA | State Seismological Bureau, Beijing |
| MOS | Moscow Magnetic Observatory, IZMIRAN |
| SHE | GFZ Helmholtz Centre for Geosciences |
| NVS | Trofimuk Institute of Petroleum Geology and Geophysics, Siberian Branch of RAS |
| PET | Institute of Cosmophysical Research and Radio Wave Propagation, RAS |
| PIL | Servicio Meteorológico Nacional, Argentina |
| SFS | Real Instituto y Observatorio de la Armada, Spain |
| TAM | Centre de Recherche en Astronomie, Astrophysique et Géophysique, and IPGP |
| TDC | DTU Space and GFZ Helmholtz Centre for Geosciences |
| VNA | Alfred Wegener Institute and GFZ Helmholtz Centre for Geosciences |
| VSS | Observatório Nacional, Brazil, and GFZ Helmholtz Centre for Geosciences |
| WMQ | China Earthquake Administration |

## 归档来源校验

```text
4fc8e07a47663c18a8b1a7b82158b497aea0790996b07ebd22bc2f45b4d74879  evidence/model/final_test/predictions_test.csv.gz
efbdc38290dfb5e769095b05329f9470002654435dfb8d5f0fed3f6c1c4a0a94  evidence/model/final_test/warning_audit_frozen_24h_ledger.csv
8c29e8f9c057fa37bebd7e5ed1c4337e067b5d8e7a34fd555f5193bbb4ddb117  evidence/model/recheck/ensemble_metrics.csv
a72ba77ec63297cc73b051425b1db56773bd22cf5c6ca3940c32cd878dc7386f  evidence/model/recheck/may2024_ensemble_minima.csv
5a9e512eef91ed1f29d503e7d08ecc790422c0512638ff17a4e749ca4b1639e9  evidence/audit/calendar_ci.csv
a25e4871e04a186de74a26035b91d3d381ee597996e5dcd6711bb07a54eb62e0  evidence/risk/predictions_test_2023_2024.csv.gz
303ff569e64f707f22e50a13152bce9d12cb426e228bd1172e2407e4beb451a5  evidence/physics/event_level_details_dst50.csv
becfd135fead30a06468764e4adb87674be8edf8debbc5f19fed37ef5e5f4282  evidence/physics/controls_dst50_nonoverlap.csv
2fb72742e09b0f996c6e411d6d7c6e1780983230003941b8a10d1cabc40071e4  evidence/physics/summary_statistics.csv
bb20c90773ff28620a7c83e1f153946fba38860619049b1f1c8e014a2ce6f8be  evidence/data/selected_stations.json
7048f668899fcdc04b199b1aab861938796d6010f1394593d4daaf5c8310ec65  review/attribution.typ
```
