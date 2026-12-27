# Dst 晚一小时的模型结构与台站表征

[第 1–25 批进度汇总](PROGRESS.md) · [首批方案](DESIGN.md) · [越线时机与台站残差](PHASE_DESIGN.md) · [实验结果](RESULTS.md) · [核验记录](../../docs/module-reports/station_structure/README.md)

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

## 第五批 · 六小时多尺度时域编码

[预登记](TIME_DESIGN.md) · [结果](TIME_RESULTS.md) · [实现](temporal.py)

沿用第一批环境及缓存，OUT5 指向新的仓库外目录。开发期逐年验收后再做后期回放。按当前、最近 2 小时和 6 小时分别提取特征，两种输入使用同一时域编码器。

```sh
python -B temporal.py "$QC" "$SOURCE" "$OUT5" 2015 2021
python -B temporal.py "$QC" "$SOURCE" "$OUT5" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT5" --temporal
python -B -m pytest -q test_structure.py test_temporal.py
```

## 第六批 · 独立校正冻结的基础预测

[预登记](OFFSET_DESIGN.md) · [结果](OFFSET_RESULTS.md) · [实现](offset.py)

沿用第一批环境及缓存，OUT1 需包含首批逐折私有预测，OUT6 为新的仓库外目录。首次开发运行补做只用 2012 年训练的基础模型，并保留 2013 年的折外分数。先核对开发期验证门槛、折外时钟和复用组，再运行后期。

```sh
python -B offset.py "$QC" "$SOURCE" "$OUT1" "$OUT6" 2015 2021
python -B offset.py "$QC" "$SOURCE" "$OUT1" "$OUT6" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT6" --offset
python -B -m pytest -q test_structure.py test_offset.py
```

## 第七批 · 三分量共同覆盖

[预登记](VECTOR_DESIGN.md) · [结果](VECTOR_RESULTS.md) · [实现](vector_field.py)

沿用第一批环境及缓存，OUT7 为新建的仓库外目录。先验证开发期的可发报样本、门槛和共同覆盖，再执行固定后期回放。训练复用第四批的拟合函数，输入来自本批重建的三分量特征。

```sh
python -B vector_field.py "$QC" "$SOURCE" "$OUT7" 2015 2021
python -B vector_field.py "$QC" "$SOURCE" "$OUT7" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT7" --vector
python -B -m pytest -q test_structure.py test_vector.py
```

## 第八批 · 全网与带间对比

[预登记](COMMON_DESIGN.md) · [结果](COMMON_RESULTS.md) · [实现](common_field.py)

沿用第七批环境及缓存，OUT7 需包含第七批同折预测。OUT8 为新建的仓库外目录。先验证开发期门槛及复用组，再执行固定后期回放。

```sh
python -B common_field.py "$QC" "$SOURCE" "$OUT7" "$OUT8" 2015 2021
python -B common_field.py "$QC" "$SOURCE" "$OUT7" "$OUT8" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT8" --common
python -B -m pytest -q test_structure.py test_common.py
```

## 第九批 · 等权磁纬带与全网站池

[预登记](BASIS_DESIGN.md) · [结果](BASIS_RESULTS.md) · [实现](common_field.py)

沿用第八批环境及缓存，OUT8 需包含第八批同折预测。OUT9 为新建的仓库外目录。先验证开发期门槛及复用组，再执行固定后期回放。

```sh
python -B common_field.py "$QC" "$SOURCE" "$OUT8" "$OUT9" 2015 2021 --basis
python -B common_field.py "$QC" "$SOURCE" "$OUT8" "$OUT9" 2022 2024 --basis
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT9" --basis
python -B -m pytest -q test_structure.py test_common.py test_basis.py
```

## 第十批 · 换基效果的种子复核

[预登记](SEED_DESIGN.md) · [结果](SEED_RESULTS.md) · [实现](common_field.py)

沿用第九批环境及缓存，OUT9 需包含第九批同折预测。OUT10 为新建的仓库外目录。先验证开发期门槛及复用组，再执行固定后期回放。

```sh
python -B common_field.py "$QC" "$SOURCE" "$OUT9" "$OUT10" 2015 2021 --repeat
python -B common_field.py "$QC" "$SOURCE" "$OUT9" "$OUT10" 2022 2024 --repeat
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT10" --repeat
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py
```

## 第十一批 · 分开激活共同量与磁纬带对比

[预登记](SPLIT_DESIGN.md) · [结果](SPLIT_RESULTS.md) · [模型](split_station.py) · [训练](common_field.py)

沿用第十批环境及缓存，OUT10 需包含第十批同折预测。OUT11 为新建的仓库外目录。先验证开发期门槛及复用组，再执行固定后期回放。

```sh
python -B common_field.py "$QC" "$SOURCE" "$OUT10" "$OUT11" 2015 2021 --split
python -B common_field.py "$QC" "$SOURCE" "$OUT10" "$OUT11" 2022 2024 --split
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT11" --split
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py
```

## 第十二批 · 同一训练轨迹的末四轮平均

[预登记](SNAPSHOT_DESIGN.md) · [结果](SNAPSHOT_RESULTS.md) · [训练](snapshots.py)

沿用第十批环境及缓存，OUT10 需包含第十批同折预测。OUT12 为新建的仓库外目录。先验证开发期门槛及复用组，再执行固定后期回放。

```sh
python -B snapshots.py "$QC" "$SOURCE" "$OUT10" "$OUT12" 2015 2021
python -B snapshots.py "$QC" "$SOURCE" "$OUT10" "$OUT12" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT12" --snapshots
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py
```

## 第十三批 · 驱动与台站的低秩交互

[预登记](LOW_RANK_DESIGN.md) · [结果](LOW_RANK_RESULTS.md) · [训练](low_rank.py)

沿用首批环境及缓存，OUT1 需包含首批同折预测。OUT13 为新建的仓库外目录。先验证开发期门槛及复用组，再执行固定后期回放。

```sh
python -B low_rank.py "$QC" "$SOURCE" "$OUT1" "$OUT13" 2015 2021
python -B low_rank.py "$QC" "$SOURCE" "$OUT1" "$OUT13" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT13" --low-rank
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py
```

## 第十四批 · 站内最大偏移与随后回落

[预登记](EXCURSION_DESIGN.md) · [结果](EXCURSION_RESULTS.md) · [训练](excursion.py)

沿用首批环境及缓存。OUT14 为新建的仓库外目录。先验证开发期门槛及复用组，再执行固定后期回放。

```sh
python -B excursion.py "$QC" "$SOURCE" "$OUT14" 2015 2021
python -B excursion.py "$QC" "$SOURCE" "$OUT14" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT14" --excursion
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py test_excursion.py
```

## 第十五批 · 同向变化和参与程度

[预登记](AGREEMENT_DESIGN.md) · [结果](AGREEMENT_RESULTS.md) · [模型](consistency.py) · [训练](excursion.py)

沿用首批环境及缓存，OUT14 需包含第十四批同折预测。OUT15 为新建的仓库外目录。先验证开发期门槛及复用组，再执行固定后期回放。

```sh
python -B excursion.py "$QC" "$SOURCE" "$OUT15" 2015 2021 --agreement "$OUT14"
python -B excursion.py "$QC" "$SOURCE" "$OUT15" 2022 2024 --agreement "$OUT14"
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT15" --agreement
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py test_excursion.py test_agreement.py
```

## 第十六批 · 回落与南向增强的显式交互

[预登记](COUPLING_DESIGN.md) · [结果](COUPLING_RESULTS.md) · [模型与训练](coupling.py)

沿用首批环境及缓存。OUT16 为新建的仓库外目录。先验证开发期门槛及配对预测，再执行固定后期回放。

```sh
python -B coupling.py "$QC" "$SOURCE" "$OUT16" 2015 2021
python -B coupling.py "$QC" "$SOURCE" "$OUT16" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT16" --coupling
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py test_excursion.py test_agreement.py test_coupling.py
```

## 第十七批 · 南向增强与减弱分开检验

[预登记](POLARITY_DESIGN.md) · [结果](POLARITY_RESULTS.md) · [模型与训练](polarity.py)

沿用首批环境及缓存，OUT16 需包含第十六批同折预测。OUT17 为新建的仓库外目录。先验证开发期门槛及配对预测，再执行固定后期回放。

```sh
python -B polarity.py "$QC" "$SOURCE" "$OUT17" 2015 2021 "$OUT16"
python -B polarity.py "$QC" "$SOURCE" "$OUT17" 2022 2024 "$OUT16"
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT17" --polarity
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py test_excursion.py test_agreement.py test_coupling.py test_polarity.py
```

## 第十八批 · 动压脉冲与台站回落

[预登记](COMPRESSION_DESIGN.md) · [结果](COMPRESSION_RESULTS.md) · [模型与训练](compression.py)

沿用首批环境及缓存。OUT18 为新建的仓库外目录。先验证开发期门槛及配对预测，再执行固定后期回放。

```sh
python -B compression.py "$QC" "$SOURCE" "$OUT18" 2015 2021
python -B compression.py "$QC" "$SOURCE" "$OUT18" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT18" --compression
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py test_excursion.py test_agreement.py test_coupling.py test_polarity.py test_compression.py
```

## 第十九批 · 南向驱动的早段与近期暴露

[预登记](EXPOSURE_DESIGN.md) · [结果](EXPOSURE_RESULTS.md) · [模型与训练](exposure.py)

沿用首批环境及缓存。OUT19 为新建的仓库外目录。先验证开发期门槛及配对预测，再执行固定后期回放。

```sh
python -B exposure.py "$QC" "$SOURCE" "$OUT19" 2015 2021
python -B exposure.py "$QC" "$SOURCE" "$OUT19" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT19" --exposure
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py test_excursion.py test_agreement.py test_coupling.py test_polarity.py test_compression.py test_exposure.py
```

## 第二十批 · 三带递推状态与台站创新量

[预登记](INNOVATION_DESIGN.md) · [结果](INNOVATION_RESULTS.md) · [模型与训练](innovation.py)

沿用首批环境及缓存，OUT13 为第十三批的同折预测目录。OUT20 为新建的仓库外目录。先验证开发期门槛及配对预测，再执行固定后期回放。

```sh
python -B innovation.py "$QC" "$SOURCE" "$OUT20" 2015 2021 "$OUT13"
python -B innovation.py "$QC" "$SOURCE" "$OUT20" 2022 2024 "$OUT13"
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT20" --innovation
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py test_excursion.py test_agreement.py test_coupling.py test_polarity.py test_compression.py test_exposure.py test_innovation.py
```

## 第二十一批 · 覆盖率与平滑滞后

[预登记](SMOOTHING_DESIGN.md) · [结果](SMOOTHING_RESULTS.md) · [模型与训练](smoothing.py)

沿用首批环境及缓存，OUT20 为第二十批的同折预测目录。OUT21 为新建的仓库外目录。先验证开发期门槛及配对预测，再执行固定后期回放。

```sh
python -B smoothing.py "$QC" "$SOURCE" "$OUT21" 2015 2021 "$OUT20"
python -B smoothing.py "$QC" "$SOURCE" "$OUT21" 2022 2024 "$OUT20"
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT21" --smoothing
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py test_excursion.py test_agreement.py test_coupling.py test_polarity.py test_compression.py test_exposure.py test_innovation.py test_smoothing.py
```

## 第二十二批 · 首次越线的逐小时条件风险

[预登记](HAZARDS_DESIGN.md) · [结果](HAZARDS_RESULTS.md) · [模型与训练](hazards.py)

沿用首批环境及缓存。OUT22 为新建的仓库外目录。先验证开发期门槛及配对预测，再执行固定后期回放。

```sh
python -B hazards.py "$QC" "$SOURCE" "$OUT22" 2015 2021
python -B hazards.py "$QC" "$SOURCE" "$OUT22" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT22" --hazards
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py test_excursion.py test_agreement.py test_coupling.py test_polarity.py test_compression.py test_exposure.py test_innovation.py test_smoothing.py test_hazards.py
```

## 第二十三批 · 按预测时段分配台站信息

[预登记](STAGES_DESIGN.md) · [结果](STAGES_RESULTS.md) · [模型与训练](stages.py)

沿用首批环境及缓存，OUT22 为第二十二批完整的折预测及年度表。OUT23 为新建的仓库外目录。先验证开发期门槛及配对预测，再执行固定后期回放。

```sh
python -B stages.py "$SOURCE" "$OUT22" "$OUT23" 2015 2021
python -B stages.py "$SOURCE" "$OUT22" "$OUT23" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT23" --stages
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py test_excursion.py test_agreement.py test_coupling.py test_polarity.py test_compression.py test_exposure.py test_innovation.py test_smoothing.py test_hazards.py test_stages.py
```

## 第二十四批 · 越线窗口与整小时提前的条件分解

[预登记](CONDITIONAL_DESIGN.md) · [结果](CONDITIONAL_RESULTS.md) · [模型与训练](conditional.py)

沿用首批环境及缓存。OUT24 为新建的仓库外目录。先验证开发期门槛及配对预测，再执行固定后期回放。

```sh
python -B conditional.py "$QC" "$SOURCE" "$OUT24" 2015 2021
python -B conditional.py "$QC" "$SOURCE" "$OUT24" 2022 2024
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT24" --conditional
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py test_excursion.py test_agreement.py test_coupling.py test_polarity.py test_compression.py test_exposure.py test_innovation.py test_smoothing.py test_hazards.py test_stages.py test_conditional.py
```

## 第二十五批 · 同场提前排序

[预登记](RANKING_DESIGN.md) · [结果](RANKING_RESULTS.md) · [模型与训练](ranking.py)

沿用首批环境及缓存，OUT24 为第二十四批完整的折预测目录。OUT25 为新建的仓库外目录。先验证开发期门槛及配对预测，再执行固定后期回放。

```sh
python -B ranking.py "$QC" "$SOURCE" "$OUT25" 2015 2021 "$OUT24"
python -B ranking.py "$QC" "$SOURCE" "$OUT25" 2022 2024 "$OUT24"
python -B review.py "$CACHE" "$SOURCE" "$WORK" "$OUT25" --ranking
python -B -m pytest -q test_structure.py test_common.py test_basis.py test_seed.py test_split.py test_snapshots.py test_low_rank.py test_excursion.py test_agreement.py test_coupling.py test_polarity.py test_compression.py test_exposure.py test_innovation.py test_smoothing.py test_hazards.py test_stages.py test_conditional.py test_ranking.py
```

按先后顺序纵向合并 OUT25 的 pairs_2015.csv 与 pairs_2022.csv，保留一行表头，得到 pairs.csv。
