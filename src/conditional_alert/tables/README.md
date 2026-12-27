# 预警汇总表

## HIST 历史对照

[hist_year.csv](hist_year.csv) 的键为 year、rule、model，覆盖十个评价年。[hist_period.csv](hist_period.csv) 改用 period、rule、model。dev、seen、all 分别表示 2015–2021、已见的 2022–2024 和完整十年。两表来自同一套评价记录。

model 为既有对照 A 或保留系统 J。cool3 采用三小时冷却。merge24_same_raw 保持 cool3 的原始触发时刻再做 24 小时链式合并。merge24_legacy 使用各自的旧合并触发阈值，另含阈值影响。

|字段|含义|
|---|---|
|n、hours、n_eligible|全年事件数、评价时点数、满足发报资格的时点数|
|raw、raw_bad|冷却或合并前的触发数、其中未落在任一事件前 0–2 小时窗口的数量|
|issued|冷却后的实发数或合并后的链数|
|early、two|至少提前一整小时的场次、其中提前两小时的场次|
|hits、missed|命中和漏报场次。零提前只计命中|
|false、g_false、other_false|未匹配实发数、按首发落在旧正跳门控窗内和窗外的虚警数|

仅保留汇总所需的 13 个数值字段。未附原始序列、逐时触发、模型文件或事件明细。使用限制与来源见[数据和致谢](../../../DATA_AND_ACKNOWLEDGEMENTS.md)。

## R01 开发年表

以下三表只覆盖七个开发评价年。分母在同一年保持一致。每一行都是同一年度在给定模型或策略下的一次评价。不同模型、口径和扰动的行不能合计为更多事件。NA 表示不适用或不可用，不能改成 0。

- [dev_arms.csv](dev_arms.csv) 共 588 行。键为 year、mask_id、view、control、seed、arm。main 和 subset 为主网与可用性子集，dst1 为 Dst 迟到一小时，station1 另加台站晚到一小时。发报时刻 t，Dst 最晚到 t−2，风到 t−1，台站在 dst1 到 t−1、station1 到 t−2。real 是真实输入，shift 为过去供体，noise 为伪值。N/N 和 S/N 分别在两段和仅未来段使用替代响应。两位编号见[检验方案](../DESIGN.md)。
- [dev_pairs.csv](dev_pairs.csv) 共 616 行，在前述键后加入参照 ref。gained、lost 按同一年度事件键统计新增和失去的提前场次。d_ 列取 arm 减 ref。净增可以从年表复加，个别事件的归属需要另有逐场记录。
- [dev_system.csv](dev_system.csv) 共 1,197 行。键为 year、rule、variant、m、r、perturb。五个策略为 main、去掉等待的 noV、取消收益条件的 noU、仅取消的 cancel_only 和仅增加的 add_only。base 为原配置，其余四组扰动仅列三小时冷却下的主策略。A、J 基准用历史年表同年同行规则，不重复收录。val_combo 列只报告组合策略在验证年的实际计数，独立模型的 104/10 预算不套用在组合上。24 小时合并口径下不适用的冷却归因保持 NA。

|字段|含义|
|---|---|
|status、wait_status|本行计算和等待支持状态|
|n_events、n_eligible|全年事件数、合资格时点数|
|n_positive_hours、n_positive_events|提前目标为正的合资格时点数及其对应的不同事件数|
|val_c、c、val_、val11_、val_combo_|验证年单臂门槛及验证年单臂、11 臂、组合发报计数。延时复用准时门槛，val_raw、val_issued、val_false 为该门槛在延迟验证输入上重放的实际计数|
|ap、brier_E、brier_H、brier_R|提前目标的平均精度及提前、命中、已越线三个目标的概率均方误差|
|crps_Z、coverage90|迟到 Dst 预测分布的连续排名概率得分与中心 90% 区间覆盖率|
|issue_rate|实发数除以合资格时点数|
|stale、soon、blocked|空触发落在越线后一小时、越线前三至五小时的次数，以及虽有原始提前触发却未实际提前的事件数|
|j_blocked_hits、j_blocked_early|保留的 J 动作受冷却阻挡，对应的原命中与原提前事件数|
|j_lost_hits、j_lost_early|上项中实际失去命中或提前的事件数|
|gained_vs_j、lost_vs_j|与 J 相比新增与丢失的提前事件数，含筛除和冷却等影响|

其余计数字段同 HIST。运行 [check_development.py](../check_development.py) 可核年度键、分母、计数恒等式、配对净差、验证预算、扰动和原定排序。脚本不重建逐时预测、完整配对身份或拟合数据。

三张表中的验证计数均按三小时冷却统计。即使评价行采用 24 小时合并，val_combo_ 仍取该行策略在验证年的原始触发，再按三小时冷却计算实发与虚警。评价年的实发、命中和虚警按该行 rule 统计。

## R02 并行路线年表

[r02_year.csv](r02_year.csv) 有 420 行。键为 route、arm、view、rule、year。每个组合仅含 2015–2021 七个开发年。n_events 与历史表 n 同义，其他计数字段沿用上文。rule 只列 cool3 与 merge24_same_raw。下面的名称对应[各模型的输入与实现](../r02/README.md)。

|route|主模型及对照|
|---|---|
|innovation|innovation 为条件残差及交互，innovation_no_interaction 去交互。另有 wind、coverage、raw 和 pseudo|
|windows|S 为站值，M 为仅覆盖，W 为风和可见 Dst，N42 为等宽伪值|
|timing|s_robust 为双时钟配对训练并按覆盖率衰减站值，s_now 只用准时输入训练，s_pair 为不加权的配对模型，m 为仅覆盖，n_pair 为伪值|
|supplement|net 为学习补报净收益，fixed 为固定补报，mean_change 将变化项固定为训练均值，A、J 是历史基准|

view 的 on 表示台站准时。仅 timing 另列 late1 和 out3，分别指站值额外晚一小时、逐个时点抹去全网最近三小时输入。g_false 和 other_false 按虚警首发时刻分组，前三条路线的两列分组由独立回放记录的虚警首发时刻与历史门控另行交叉计算。门控只作事后分组，不参与新分数拟合。

[check_r02.py](../check_r02.py) 检查字段、完整性、历史基准、计数与分母，并计算相同年度的差及去一年敏感性。后者仅从总差扣除该年，不重新训练。年度总数不能恢复逐场身份、发报序列或当时可见的特征。

24 小时合并时，一条链只计一次发报。首次触发时刻用于确定发报时间和虚警所属的历史门控窗，命中提前量按链内实际匹配事件的触发时刻计算。两种时刻可能不同。

## R03 配对检验年表

[r03_year.csv](r03_year.csv) 共 364 行。各结构检验同样使用 route、arm、view、rule、year 作键。n_events 表示全年事件数，计数字段同历史对照。两种口径分别为三小时冷却与同触发 24 小时合并。g_false、other_false 以虚警首发时刻按历史门控事后分组。只在 fallback 路线另列 late1 和 out3，定义见[R03 方案](../R03.md)。

|route|主比较|其他对照|
|---|---|---|
|response|raw_main 减 innovation，替换主效应，保留残差交互|wind、coverage、raw、pseudo|
|allocation|S_q 减 S，固定近窗总概率|M、N42_q、W|
|fallback|guard 减 plain，关闭整个台站附加项|wind、coverage、noise|

[check_r03.py](../check_r03.py) 从年表复核同样本、同触发计数、主比较、去一年总差与虚警增加年份。若两臂年度总数一致，仍需检查逐时掩码和同一事件的匹配才能说明原因。没有补报训练行。

## R04 年度与配对表

- [r04_year.csv](r04_year.csv) 收录 18 个臂、7 年、两套动作规则的 252 个计数位置。键为 `route,arm,view,rule,year`。`view=on` 表示台站按规定时钟可见。`cool3` 为主口径，`merge24_same_raw` 对同一批原始触发按 24 小时合并。模型名和对照顺序见[拟合前方案](../R04.md)。
- `n_events,n_eligible` 为全年事件数与合资格小时数。`raw,raw_bad` 为冷却前的原始触发和空触发数。`issued` 为实际发报数或链数。`early,two,hits,missed` 为至少提前一小时、提前两小时、命中和漏报场次。`false,g_false,other_false` 为虚警总数与正跳窗内、窗外虚警，按实际首发或链首分组。链内匹配用实际触发时刻。
- [r04_pairs.csv](r04_pairs.csv) 有 14 个同路线配对 × 7 年 × 两种规则，共 196 行。增加 `ref` 标明对照。`gained,lost` 为按同一事件键匹配的新增与丢失提前场数。`d_early,d_hits,d_false` 为主臂减对照，正的虚警差表示虚警增加。
- [检查程序](../check_r04.py)使用上述两表和 [hist_year.csv](hist_year.csv) 的开发年参照。程序检查分母、计数关系与配对可行性，输出去一年差和相对 A、J 的年度失败条件。汇总表不能重建具体事件身份、阈值或完整触发序列。

## R05 年度与配对表

- [r05_year.csv](r05_year.csv) 沿用 R04 字段。键为 `route,arm,view,rule,year`，`view=on` 表示按预设时钟可见。计有 19 个臂位、7 年、两套动作规则，共 266 行。四处 `joint` 均为 [R04 同一参照](r04_year.csv)，去重后 16 种方法、224 行。`cool3` 为三小时冷却，`merge24_same_raw` 对相同原始触发另作 24 小时合并。
- `n_events,n_eligible` 为事件数和合资格小时数。`raw,raw_bad,issued` 为原始触发、空触发和实发或链数。`early,two,hits,missed` 分别为提前、提前两小时、命中和漏报场次。`false,g_false,other_false` 为虚警及其中正跳窗内、窗外次数，按实发或链首分组。链内匹配按实际触发时刻计提前。
- [r05_pairs.csv](r05_pairs.csv) 增加 `ref`。15 组同路线配对 × 7 年 × 两种规则，共 210 行。`gained,lost` 逐场配对新增与丢失的提前，`d_early,d_hits,d_false` 分别为主臂减对照的提前、命中和虚警差。虚警差为正表示变差。
- [核查程序](../check_r05.py)还读取 [hist_year.csv](hist_year.csv) 中的开发年和上轮联合参照。程序核分母、计数、参照一致性、配对可行性、去掉一年后的净差以及相对 A、J 逐年失败条件。汇总表无法重建具体事件身份、阈值或完整触发序列。

## R06 新增台站一小时信息的配对比较

限 2015—2021 开发年。见[设计](../R06.md)和[年度核对程序](../check_r06.py)。在仓库根目录运行 `python -B src/conditional_alert/check_r06.py`，同时读取原有 `hist_year.csv` 中对应七年的 A、J 参照。程序从三张汇总表重算配对、误差与年度判据。重建时钟、拟合、选阈和逐场身份核对需要本地原档。

- `route` 取 continuous（连续回归排序）、window（近窗 H）、background（背景与负对照 H）、early_loss（目标比较，臂名前缀标明 H 或 E）。`arm` 见设计。20 个执行位置含 4 个重复验证，按 16 个不同配置解释。`rule` 取 cool3 或 merge24_same_raw。`year` 均为评价年。
- [r06_year.csv](r06_year.csv) 有 280 行。`n_events` 是全年场数，`n_eligible` 为合资格小时数。`raw`、`raw_bad`、`issued` 为原始触发、空触发、冷却或合并后发报。`early` 含 `two`，分别为至少提前一小时、提前两小时的场数。`hits` 包括零提前，`missed` 为漏报，`false` 为虚警次数。`g_false` 与 `other_false` 为既有正跳诊断窗内外的虚警，分组只作事后诊断。
- [r06_pairs.csv](r06_pairs.csv) 有 350 行。21 个同路线配对和 4 个跨路线配对，各含两规则、七年。`ref_route` 和 `ref` 标记参照。`nXY` 的 X 为参照状态，Y 为当前状态，m、0、1、2 依次表示漏报、零提前、提前一小时、提前两小时。这 16 格之和是当年事件数。虚警不占事件格。
- [r06_errors.csv](r06_errors.csv) 有 245 行。`n`、`sae`、`sse` 分别为样本数、绝对误差和、平方误差和。`horizon` 为 −1、0、1、2 时是连续 Dst 的共同时点，合并后用 Σsae/Σn 和 √(Σsse/Σn) 求 MAE、RMSE，单位 nT。H 或 E 为各自的二元目标，Brier 分数为 Σsse/Σn，取全部合资格时点。禁止将回归排序分数当概率，或用不同目标的 Brier 直接评优。

## R07 有限修正与提前触发

限 2015—2021 已见开发年。[实验设计](../R07.md)列出四条路线及各臂。运行 `python -B src/conditional_alert/check_r07.py`，程序复用 [R06 的计数函数](../check_r06.py)，并读取 `hist_year.csv` 中同年 A/J 及 `r06_year.csv` 中 C/S 参照。汇总只支持计数核查，无法恢复逐时分数或重建模型。

- [r07_year.csv](r07_year.csv) 共 266 行，沿用上方 R06 年表字段。路线为 bounded、event_loss、persistent、drift。19 个执行位置包括重复拟合的 C、S、B，按 15 种配置解释。`rule` 分 cool3 和 merge24_same_raw。
- [r07_pairs.csv](r07_pairs.csv) 共 266 行，按同路线 19 个比较、七年、两种规则。`nXY` 的 X 为参照，Y 为新臂，m、0、1、2 分别指漏报、零提前、早一小时、早两小时。每一行的 16 格合计为当年事件数。
- [r07_flow.csv](r07_flow.csv) 共 21 行。三小时冷却的 C、S、B 各七年。`opportunity` 为有提前发报资格的场数，`fire` 为有原始提前触发的场数，`blocked` 为提前触发均被挡住的场数，`early` 为最终早报场数。`k` 是所有合资格小时的原始触发总次数。
- [r07_rank.csv](r07_rank.csv) 共 21 行。S/C、B/C、B/S 各七年。`both_opportunity` 和 `no_opportunity` 区分有无共同提前机会。其余排名统计只含有机会的场次。`rank_up/same/down` 按最佳名次是否前移、不变、后移计场。`inside/straddles/outside` 按新臂同分名次区间与参照 K 的相对位置计场，末位 ≤K 为在内，首位 >K 为在外，其余跨界。`sum_dk` 是对有机会的每场重复计入当年 ΔK 后的和，不能当作年度总触发次数差。`sum_rank_gain` 为参照名次减新名次之和，`sum_dm` 是两者之和，即逐场 Δ(K−r) 的总和。
- `gained/lost` 记录早报新增及丢失。`lost_without_fire/lost_blocked` 按新臂没有原始提前触发、触发均被挡住划分丢失。`lost_inside/outside/straddles` 按参照 K 划分同一批丢失。`gain_without_ref_fire/gain_ref_blocked` 按参照臂未提前触发或触发被挡划分新增。排名仅在发报锁定后计算。

## R08　低磁纬分区与混合降幅

[预登记](../R08.md)　[结果](../RESULTS.md)　[核对程序](../check_r08.py)。六表只含已见开发年份的汇总。运行 `python -B src/conditional_alert/check_r08.py` 复算年度计数、配对、验收、分组和误差汇总。不能从表内还原逐时评分、首次越线时刻或再训练模型。

- `r08_year.csv` 280 行、`r08_pairs.csv` 266 行，沿用 R07 同类字段。`sectors` 为主分类，`residual` 为连续预测，`placebo` 检查空间归属，`wind` 为太阳风交互。前两条路线同名臂的拟合目标不同。sectors 与 placebo 的 Q 为独立复现，统计配置时只计一次。配对以参照为行、新模型为列，m、0、1、2 分别表示漏报、越线当小时、提前 1 小时和提前 2 小时。
- `r08_flow.csv` 21 行与 `r08_rank.csv` 14 行沿用 R07 同类字段，只针对主分类 C、P、Q 及 Q/P、Q/C。年度排名仅作事后诊断。三小时冷却主判与 24 小时链式敏感性使用相同原始触发。
- `r08_errors.csv` 140 行，连续四臂、七年、五种 `horizon`。−1、0、1、2 为相对发报小时，`net3` 为预测的两端之差减实测的两端之差。`n` 是共同完整样本数，`sae`、`sse` 分别是绝对误差和与平方误差和。先合计再除以样本数，后者再开平方。每臂每步全年份共用 56,435 行。
- `r08_groups.csv` 112 行，按两项主比较、两种规则、七年、四类分别报。`sync`、`ready_zero`、`unready` 分别为就绪且分区幅度为正、就绪且为零、未就绪。`no_chance` 表示没有合资格提前时点的事件。按先 e−2、再 e−1 取最早合资格时点。`events` 为场数，`q_early`、`ref_early`、`kept`、`gained`、`lost` 分别为 Q 早报、参照早报、共有、新增及丢失的早报。每个比较和规则分开核足 107 场，不能跨比较相加。
- `eligible` 为按实际时点分组的合资格小时数，共 56,453 个。`q_false`、`ref_false` 为分别按实际虚警首发或链首分组的次数。无机会组没有对应的时点，三项均记 `NA`。它们和事件组使用不同分母。

## R09 前推融合

[研究设计](../R09.md)说明 2015—2021 开发回放、前推截止年、评分和验收规则。[核验脚本](../check_r09.py)按键检查以下六表。A 仅指 R05 additive，Q 为 R08 sectors/Q。历史原 A 记 HIST_A，历史数值仍从 hist_year.csv 的 A 行读取。以 cool3 为主，merge24_same_raw 保持相同的原始触发并按相邻差不超过 24 小时合链。F 在三条路线重复拟合，汇总时不重复累加。

- [r09_year.csv](r09_year.csv) 有 252 行。route、arm、rule、year 标明路线、评分、规则与评价年。n_events、n_eligible 为事件和合资格小时。raw、raw_bad 是触发总数和未覆盖越线窗口的触发数。issued、early、two、hits、missed、false 分别为实际发报、提前至少一小时、提前两小时、命中、漏报和虚警，g_false 与 other_false 拆分沿用历史正跳窗口径。提前一小时为 early−two，当小时为 hits−early，总提前小时为 early+two。
- [r09_pairs.csv](r09_pairs.csv) 有 252 行。ref_route、ref 为参照，route、arm 为主臂。n 后第一位为参照状态，第二位为主臂状态。m、0、1、2 对应漏报、当小时、提前一小时和两小时。每个配对每个规则单独核足 107 场。不要跨配对或规则累加场数。
- [r09_flow.csv](r09_flow.csv) 有 21 行。主规则下 A、Q、F 分别按年度列出 no_opportunity 无合资格提前时点、not_triggered 有机会但未触发、blocked 有提前触发却被冷却挡住、early 已早报四类事件。opportunity、fire 分别是有机会和有提前触发的事件数，k 为全年原始触发小时数。
- [r09_groups.csv](r09_groups.csv) 有 56 行。每年每条规则按 A、Q 实际早报事后分组，both、a_only、q_only、neither 依次为都早、仅 A 早、仅 Q 早、都没早。events 为组内事件数，missed、zero、one、two 为 F 对这些事件的四种结果。空组计数为 0，不计算比率。这些分组不参与选阈。
- [r09_overlap.csv](r09_overlap.csv) 有 252 行。键同配对表。common_raw、common_issued、common_false 分别数双方同一时刻触发、实发和虚警。链式口径按链首。是否命中同一场另看配对表。
- [r09_intervals.csv](r09_intervals.csv) 有 40 行。18 对加 F 对 HIST_A、J，按两种规则分列。min_omit 为每次删去一个年份后最小早报差。early、hits、false、hours 为主臂减参照的早报、命中、虚警、总提前小时差。lo 和 hi 是按七个年份等概率有放回配对抽七次、重复 20,000 组的 2.5% 和 97.5% 线性分位数。抽样引擎为 NumPy PCG64，种子 20261227。七年重抽只描述开发年敏感性。

## R10 发报量约束

[研究设计](../R10.md)给出 2015—2021 七折开发期、模型、可见时钟及验证选阈。各表由[核验脚本](../check_r10.py)读取。A 是第五轮 additive，Q 是第八轮 Q，F 为第九轮原融合。历史参照 HIST_A、J 来自 hist_year.csv 的 A、J。主规则 cool3 的冷却间隔为三小时。merge24_same_raw 用同一批原始触发按相邻差不超过 24 小时合链。重复的执行位置只用于跨路线复核。

- [r10_year.csv](r10_year.csv) 有 308 行。route、arm、rule、year 标明路线、策略、规则与评价年。n_events、n_eligible 为事件和合资格小时。raw、raw_bad 是触发总数和未覆盖越线窗口的触发数。issued、early、two、hits、missed、false 分别为实际发报或链首、提前至少一小时、提前两小时、命中、漏报和虚警。g_false、other_false 以原有正跳窗分列虚警。提前一小时为 early−two，当小时为 hits−early，总提前小时为 early+two。
- [r10_pairs.csv](r10_pairs.csv) 有 322 行。以 ref_route、ref 为参照，route、arm 为比较对象。n 加两个字符，前者为参照的状态，后者为比较对象的状态。m、0、1、2 分别为漏报、当小时、提前一小时、提前两小时。每一格按事件计。
- [r10_overlap.csv](r10_overlap.csv) 有 322 行。common_raw、common_issued、common_false 分别统计两策略同刻原始触发、实发或链首、虚警。共同命中场数要从转移矩阵计算。cool3 下 raw−issued 是被冷却挡住的触发次数。
- [r10_budget.csv](r10_budget.csv) 有 154 行。每个位置和年份列出原始触发 raw、冷却实发 issued、虚警 false。anchor 是上一年 A 采用标准法所得的三个实际计数，cap 是各策略验证时适用的上限，val 是其验证实绩，eval 是次年实绩。标准 raw 上限 104，故未单独限制实发时其逻辑上限也为 104。标准虚警上限为 10。评价年不适用这些上限。
- [r10_rank.csv](r10_rank.csv) 有 35 行。每年只在合资格时点做离线等次数排序，有限零分也可入选。tied 是全体合资格中等于最后入选分数的时点数，selected_tied 为其中入选数。issued 固定为 16，其余字段同年度表。此处各时点需知道全年排名。
- [r10_false.csv](r10_false.csv) 有 42 行。三小时规则实发虚警先分出 previous 即 t−1 首次越线，余按下一次越线时点分为 next3_6、next7_24。未见者按有无完整 24 小时随访分为 none24、short。只在同年内判断。
- [r10_changes.csv](r10_changes.csv) 有 21 行。P 对 A、F、V 的虚警以实发时点求集合差和交集。new、removed、same 分别为新增、消除、同刻，后缀为相同的五类。均为事后描述。
- [r10_intervals.csv](r10_intervals.csv) 有 50 行。23 个岗内配对及 P 对两项历史参照，每种规则各一行。差值均按比较对象减参照。min_omit 为删去任一年后早报净差的最小值，d_raw、d_issued 为触发差和实发差。early、hits、false、hours、issued 加后缀 lo、hi 表示按年成对重抽总差的 2.5% 和 97.5% 分位数。pass_r09、pass_r10 分列原判据和增加总实发约束的判据，retain_f 仅在 P/F 检查保住早报且减少虚警。1 为通过，0 表示未通过或不适用。仅主规则参与判定。

核验脚本检查表间关系和既有对照，不能从汇总计数重建原始评分、门槛或事件身份。

## R11 提前时点排序

[方案](../R11.md)与[实现](../r11/README.md)规定训练时钟和配对方式。以下七表共 1,202 行，限 2015—2021 开发期。[核验脚本](../check_r11.py)另读 r10_year.csv 中的 A、F 和 hist_year.csv 中开发年 HIST_A、J。跨路线重复执行的位置不能相加。主规则 cool3 间隔至少三小时，merge24_same_raw 将同一组触发按相邻差不超过 24 小时合链。

- [r11_year.csv](r11_year.csv) 有 322 行，按 route、arm、rule、year 区分路线、策略、规则、评价年。n_events 为越线场次，n_eligible 为合资格小时。raw、raw_bad 分别是触发次数和未覆盖越线窗口的触发次数。issued 是实际发报次数或链首数。early、two、hits、missed 分别为早报、提前两小时、总命中、漏报场次。early−two 给出提前一小时场次，hits−early 给出当小时命中，early+two 为总提前小时。false 为虚警次数，g_false 和 other_false 按原有正跳窗分列虚警。
- [r11_pairs.csv](r11_pairs.csv) 有 350 行。每个岗内比较、每种规则及每年一张 4×4 事件转移矩阵。ref_route、ref 是参照，route、arm 为比较对象。n 后第一字符标参照状态，第二字符标比较对象状态。m、0、1、2 对应漏报、当小时、提前一小时、提前两小时。M/T 两处均留。
- [r11_overlap.csv](r11_overlap.csv) 有 350 行，键同转移表。common_raw、common_issued、common_false 为同刻触发、同刻实发、同刻虚警次数。链式合并时后两项按链首。计数与是否命中同一事件分开。
- [r11_flow.csv](r11_flow.csv) 有 42 行。按 timing 路线的六种 arm 和 year 列出 cool3 结果。no_chance、no_trigger、blocked、early 依次为无合资格提前点、有机会但没有提前触发、提前触发全被冷却挡住、已早报。四类互斥。跨模型的机会状态交叉表仅留本地。
- [r11_rank.csv](r11_rank.csv) 有 42 行，键同机会表。各年从合资格时点中按分数降序、同分按 UTC 早者优先，含零分，与已选时点至少相隔三小时，取 16 个再按时间匹配。tied、selected_tied 为最终入选边界分数在全池同分时点数和实际入选数。其余字段同年度表。仅作离线比较。
- [r11_race.csv](r11_race.csv) 有 42 行，键同机会表。comparable 是当小时与至少一个提前时点均合资格的场次。higher、equal、lower 是该场最高提前分相对当小时分严格大于、相等、小于的场次。该表不参与拟合或选阈。
- [r11_intervals.csv](r11_intervals.csv) 有 54 行。25 个岗内配对位置另加 M/HIST_A、M/J，每种规则各一行。差值均为比较对象减参照。min_omit 为去掉任一年后最小早报差。d_raw 和 d_issued 是触发、实发合计差。pass_r09、pass_r10 标记原判和严格判，1 为通过，敏感性行的零仅为占位。early、hits、false、hours、issued 加后缀 _lo、_hi，给出七年成对重抽 20,000 次的五项总差 2.5% 和 97.5% 线性分位数。抽样只描述已见年。
