# 三项可独立运行的结构检验

这三个包对应[配对检验](../R03.md)。调用方提供在该时刻可见且按拟合期完成变换的数组。以下测试只用人工输入，无需历史模型、原始观测或网络。

|包|唯一比较项|适用边界|
|---|---|---|
|[raw_main](raw_main/README.md)|保留站值主效应和条件残差交互|输入含 35 项公共量与两组 14 项响应。替换设计矩阵，配合[前一轮条件残差估计](../r02/innovation/README.md)使用|
|[redistribution](redistribution/README.md)|固定前四类概率总和，改变相对分配|上游须给出[五列概率](../r02/windows/README.md)，只有提前分 E 时无法复原|
|[fallback](fallback/README.md)|以最近三小时的有效站数决定是否关闭附加项|两个模型共用系数。检查同阈与各自阈值下的差异，单列自然缺测与人为压力|

从仓库根执行 `python -B -m unittest discover -s src/conditional_alert/r03 -t src`。依赖 NumPy 和标准库。完整逐年评价另需按授权准备数据、按折重建站网、隔离标签、验证年选阈与逐小时冷却。见[公开核验记录](../../../docs/module-reports/conditional_alert/README.md)。
