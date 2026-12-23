# 从证据表定位论文图表

正文、补充材料、研究摘要和答辩备忘使用彼此独立的图表编号。正文以图 1 起，补充材料以图 S1 起。单图均由 Typst 绘制。源文件夹内的图名对应同名 PDF，各节通过 #im 调用。正文汇总采用逐时种子均值集成，另行注明时除外。

## 原表与二次计算

`plots-provenance.tsv` 为制图资料与实验目录的对应表，第一列是 `plots/` 下的文件名，第二列从配套复现包中的 `evidence/` 起算。对应关系按净化打包前的完整文件 SHA-256 逐项相同确定。打包时可能移除机器路径和环境细节，最终以复现包内部校验清单为准。为便于抽查还保留部分未直接绘出的数表。其余制图数据如下。

1. `plots/ensemble.csv` 从 `evidence/model/final_test/predictions_test.csv.gz` 计算。九种方法各有三份种子记录，每份有 17,482 行。按模型、UTC 时刻和时效分别求三个预测的算术平均，逐个时效与 obs_h1、obs_h2、obs_h3 计算 RMSE、MAE 和 Pearson 相关。三时效算术平均分别写入 rmse、mae、corr。skill 是 1 减平均 RMSE 与持续性平均 RMSE 之比。tail1 到 tail3 只在相应目标观测 ≤ −100 nT 时计算。参数量来自同目录 metrics_summary.csv。两个独立复核入口为 `evidence/model/recheck/ensemble_metrics.csv` 和 `evidence/audit/increments.csv`。
2. `plots/may_forecast.csv` 使用相同的逐时集成。令时刻 u 为验证时段起点，索引 u 读出实测，u−1、u−2、u−3 分别读出 1、2、3 小时预测，横轴标在 u+1。选 2024 年 5 月 9 日零时至 14 日 23 时的全部 144 个验证时段。独立谷值表在 `evidence/model/recheck/may2024_ensemble_minima.csv`。按未四舍五入的分数计算偏差和相位。
3. `plots/risk_pr.csv` 来自 `evidence/risk/predictions_test_2023_2024.csv.gz`，筛选第 8 列为 True 的测试时刻，按原顺序取第 9、15、16 列。第一列为越线标签，后二列为 B、C 逻辑回归分数。PR 曲线用分数降序，等值合并。各项 AP 源表见 risk 模块。
4. `may2024.csv` 是 [NASA OMNI2 2024 小时档](https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2024.dat) 的绘图节选，仅有第 131 日 08 时至 132 日 13 时的 30 个时段，先按原记录起点选择，以小时末绘出。按从 1 开始的列号取 2、3、17、25、24、29、41 列，依次为年积日、UTC 时、GSM 坐标 Bz、速度、质子密度、动压、京都 Dst。完整 2023 和 2024 年档的相应 Dst 与三种子输出表的 472,014 行当前值、时刻及未来三个值逐一核对，运行摘录见 `main-check.txt`。

5. `plots/op_curve.csv` 节选 `evidence/opportunity/pr_curve.csv.gz`。筛选 `persistence`、`gnn_identity` 和 `gnn_dynamic_obs`，按原顺序取第 1、2、3、12、13、14、15 列。图 S6 的横阶取新增查全率对应的查准率。两幅图共六条曲线的积分均用 `op_metrics.csv` 独立核对。

## 观测和插图的使用边界

地图使用 [Natural Earth 1:110m 陆地多边形](https://www.naturalearthdata.com/) 的公有领域底图。仅代表海陆轮廓，未赋予政治边界含义。其他资料及使用条款见论文与补充材料 S10、S11。英国南极调查局发布的分箱观测按开放政府许可 3.0 引用。SOPHIE 目录派生数据按 CC BY-NC-SA 4.0 标注。密歇根大学动压脉冲事件档采用 CC BY-NC 4.0。保留京都、SPDF、WDC、INTERMAGNET 和 SuperMAG 台网致谢。制作图表时对原始观测进行了筛选、变化量计算、配对、聚合或训练后推断。附表中部分差分和预报可能还原历史指数。请按各来源条款在非商业课程研究范围内使用。
