# Dst 晚一小时的模型结构与台站表征

[首批方案](DESIGN.md) · [越线时机与台站残差](PHASE_DESIGN.md) · [实验结果](RESULTS.md) · [核验记录](../../docs/module-reports/station_structure/README.md)

把研究重点从[发报决策](../continuous_alert/README.md)移到实际模型训练。按同一时钟比较特征提取、缺测覆盖和网络结构。保留历史参考 A、J。它们的验证过程不同于本批，结构归因只用同批对照。J 仍作为参考方案。

## 如何复算

Python 3.12 和[固定依赖](../early_alert/requirements.txt)。在本模块目录下单线程运行。QC 为[主期质控档](../data/README.md)，SOURCE 指向[异步模型缓存](../async_alert/README.md)，包括 2012 年起的年度 raw 文件。CACHE 为[第四轮](../jump_followup/README.md)模型，WORK 为[补估实验](../uncertain_alert/README.md)缓存。只加载本人生成且可信的缓存。OUT1、OUT2 分别指定两个全新的仓库外目录。中断后只可在同版本、同数据的原目录接续，已有折预测会复用。数值库差异可能影响末位。

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B experiment.py "$QC" "$SOURCE" "$OUT1" 2015 2021
python -B experiment.py "$QC" "$SOURCE" "$OUT1" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT1"
python -B phase.py "$QC" "$SOURCE" "$OUT1" "$OUT2" 2015 2021
python -B phase.py "$QC" "$SOURCE" "$OUT1" "$OUT2" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT2" --phase
python -B -m pytest -q test_structure.py
```

[输入](geo_inputs.py)重建每年的水平场差分，首行缺失。三带分界按绝对磁纬 40°、60°，各有 32、21、15 站。各组输入宽度相同。legacy 通道只额外输入异步缓存的第 26–43 列在三个尺度的统计，包含风场变化，不能与空间组解释为单因素对照。掩码及基础组的被消融通道置零。新特征使用实际可见值，站点不足时用零并保留覆盖率。缺测本身可能含有信息。

[门控网络](dual.py)将 25 项基础输入编码为 16 维，将每个尺度的 21 维输入用共享线性层和 SiLU 编码为 8 维，再将三个尺度投影至 12 维。驱动编码与三尺度覆盖率生成 12 个 sigmoid 门值。融合层与基础输入的线性支路共同打分。[第二批](phase.py)只在训练段逐站拟合风场响应回归，四分类使用 softmax，未到的 Dst 仅定义监督标签。

[逐年训练](experiment.py)保留私有预测供[独立复核](review.py)，不保存模型到仓库。annual.csv 记录验证预算、门槛和测试统计。paired.csv 的得失对 J 计算。changes.csv 只记录存在不同结果的事件，−1 代表漏报，0 代表零提前。false_changes.csv 为主候选与 J 不同的虚警首发时刻。uncertainty.csv 以年份为单位配对重抽十年 5,000 次，种子 42，给出差值分位数及去任一年范围。所有年份已见，区间未校正选优，不能推断上线效果。数据来源与引用见[致谢](../../DATA_AND_ACKNOWLEDGEMENTS.md)。

## 第三批 · Dst 辅助监督

[预登记](AUX_DESIGN.md) · [结果与机制检验](AUX_RESULTS.md) · [训练](delayed.py)

沿用第一批环境及缓存，OUT3 为新的仓库外目录。第一批预测须与原代码、观测与时钟匹配。使用下列命令，开发期验收后再运行后期。

```sh
python -B delayed.py "$QC" "$SOURCE" "$OUT1" "$OUT3" 2015 2021
python -B delayed.py "$QC" "$SOURCE" "$OUT1" "$OUT3" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT3" --aux
python -B -m pytest -q test_structure.py
```

[机制表](tables/delayed/mechanisms.csv)按年和输入分别统计全部合资格小时及整小时提前机会中的有效回归目标数 n、绝对误差和与均值，单位 nT。持续性假定变化为零。hours 与 early_hours 是全体合资格小时和提前机会数。AP 在全年合资格小时上计算，同一输入同年两行重复给出该年的 AP，汇总时每年只计一次。[交互表](tables/delayed/interactions.csv)用空间表征的辅助学习增量减去相应对照的增量。正的虚警差代表更多虚警。

## 第四批 · 回落和再次增强

[预登记](PULSE_DESIGN.md) · [结果](PULSE_RESULTS.md) · [实现](pulse.py)

沿用第一批环境及缓存，OUT4 为新的仓库外目录。先核对开发期验证门槛和复用组，再运行后期。

```sh
python -B pulse.py "$QC" "$SOURCE" "$OUT1" "$OUT4" 2015 2021
python -B pulse.py "$QC" "$SOURCE" "$OUT1" "$OUT4" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT4" --pulse
python -B -m pytest -q test_structure.py test_pulse.py
```
