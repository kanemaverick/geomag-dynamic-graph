# 2006–08 SOPHIE 网络档案

从数据工作区运行，源码目录记为 src。Python 3.13.7，NumPy 2.3.3，psutil 仅用于记录峰值。所需小时档和五分钟档放在 processed，SOPHIEdataset.csv 为 UCL EPT80 v1 原目录。

```sh
python -B -m unittest discover -s src -v
python src/network.py SOPHIEdataset.csv
python src/summary.py
python src/additional.py
python src/check_results.py SOPHIEdataset.csv
```

polar5_results 下 counts.npz 为本地计算缓存。随附文件按以下规则阅读。

* selection.csv、catalog.json、pairing.csv 记录过滤、星号缺口、匹配和落选原因。inclusion.csv 给各配对的最小分母和纳入掩码。cluster_counts.csv、day_clusters.csv 给日簇大小和逐日入样数。
* curves.csv、effects.csv 的密度和差均为比例，乘 100 得百分点。epoch 为分钟或 pre、post、late、strict_post。event 和 control 是未减基线的组内均值。did 是逐对减基线后的组间差。N_minus_dN 是逐对信号差。后缀 low 和 high 给区间。分区主表为 all、night、day，另有区域内不另限 10 站的 any_pair 诊断。denominators.csv 给入样分母。年度和全期分别自举。
* pair_effects.csv.gz 给逐对、阈值、区域和窗口的两臂原值、变化、差中差和分母均值。include_min10 标明是否按区域十站纳入。lag_counts.csv.gz 逐对逐臂逐时给完整分母和三阈值分子。stations 表示实际参与站对的站数，den 为无序站对数，edges06/07/08 为对应正边数。分母为零时密度缺测。
* lag_counts.csv.gz 六个十六进制掩码以 int.from_bytes(bytes.fromhex(value),"little") 解码，最低位为 station_order.csv 的 bit 0。night 为夜侧归属，mlt_fallback 为末槽需估算，dN_lt10/N_lt10 为各信号不足 10 个有效时槽，dN_active/N_active 为实际参与全网站对。station_missing.csv 给逐站计数。
* sector_difference.csv 和 common_pair_*.csv 是看到原分区结果后追加的两项核验。供站观测和目录原表均不随包分发。
