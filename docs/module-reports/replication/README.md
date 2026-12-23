# 时间复验的运行与表格

本目录只使用已归档资料。运行环境为 Python 3.13.7、NumPy 2.3.3、netCDF4 1.7.2，psutil 可选。把本目录脚本连同 frozen 放在工作区的 src 下，在工作区执行。原数据及中间缓存不随证据分发。

* raw/Shore-ds07.nc、processed/polar.npz、processed/polar5.npz 依据 basdata 的规范获得。SOPHIEdataset.csv 使用对应的 UCL v1 目录。
* polar5_results/counts.npz 与 sector_difference.csv 来自封存的第一轮。若需重建缓存，请在独立空工作区依序运行下列前三个命令。生产环境直接只读原缓存。其余命令仅写 replication_results，目录中的 early.npz 和 discovery.npz 是本地网络计数缓存。

```sh
python src/frozen/network.py SOPHIEdataset.csv
python src/frozen/summary.py
python src/frozen/additional.py
python -B -m unittest discover -s src -v
python src/replay.py SOPHIEdataset.csv
python src/estimate.py
python src/independent.py SOPHIEdataset.csv
```

frozen 保存第一轮的原样依赖，early.py 只改时期和输出名。replay.py 按月读取 1997–2004，每月结束只保留上一日用于衔接，随后从已封存的五分钟档重放 2006–08。两期各以自己的首日零时为分钟索引起点。estimate.py 只对两个区域同一批入选事件作统计，单位为百分点。independent.py 使用分钟占用和独立日期算法重建匹配、复算逐事件差中差和区间。

* selection.csv、pairing.csv、catalog.json 对应 1997–2004。discovery_ 前缀的同名文件为 2006–08 原记录。included_early.csv 和 included_discovery.csv 记录各配对最少有效站数和是否通过全部条件。
* monthly_input.csv 列出实际纳入 96 个月的完整性与小时回聚合误差。scalar_checks.csv 是含跨月窗的逐站对检验。environment.json 给输入 SHA-256 和环境信息。
* counts.csv、coverage.csv、event_days.csv、event_months.csv 记录不同期间的分母和聚类大小。zero_den_before 计入筛选前所有事件与对照、两类信号和全部时刻。min_den_dN 等只计同时合格的样本。fallback_dN_all_regions 是全网实际参与 ΔN 的站中因末槽无 MLT 而用训练坐标估计的次数。
* effects.csv 中 period 指时间段，year 为 all 或公历年。primary=1 为唯一主对比，window 为 pre 或 strict_post，region 为 all、night、day、night_minus_day。全部均值与区间已乘 100，单位为百分点。day 和 month 分别指按事件 UTC 日或按年和月联合聚类。
* event_did_pp.csv.gz 给逐事件聚合后的差中差，r6/r7/r8 分别对应 0.6/0.7/0.8 阈值。按 period + id 关联各期配对表。没有原始台站值或逐站时序。
