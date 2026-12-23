# %% [markdown]
# # 预报命中了，来得及吗？
# **2023—2024 年 Dst 复核实验 · 约 8 分钟**
#
# 2024 年 5 月 11 日 02–03 UTC 这一小时，Dst 跌到 −406 nT。00 UTC 发的预报差了多少？
# 先独立算一次，再看为什么比较两条曲线的谷值会得到另一个答案。
#
# Dst 概括低纬地磁扰动，负向跌幅大通常表示磁暴强。本课用冻结的历史预报查三件事，
# 即平均误差、极端时刻的误差和警报提前量。所有时刻均为 UTC，Z 表示 UTC。
# 可从上到下运行，或直接读已核实的输出。只需 Python 与 NumPy。
#
# ## 1　每一行预报指向哪三个小时？
#
# 归档行标 $t$ 是**最近输入小时的起点**，该小时为 $[t,t+1)$，到末时 $t+1$ 才发报。
# 时效 $h$ 的目标为 $[t+h,t+h+1)$，验证末时距发布末时正好 $h$ 小时。
# 两个完整日历年有 17,544 小时。段首留 59 小时历史，段尾留 3 个目标。
# 为节省空间，完全相同的预测流共用存储。整数除以相应的 10 次幂即可还原数值。
# %%
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
with np.load(base / "forecast.npz", allow_pickle=False) as z:
    names, seeds = z["models"].tolist(), z["seeds"].tolist()
    start, dst = z["start"], z["dst"].astype(float)
    streams = z["integer"] / (10 ** z["decimals"].astype(np.int64))
    raw = streams[z["lookup"]]  # 模型 × 种子 × 起点 × 时效
    del streams

grid = np.arange("2023-01-01T00", "2025-01-01T00", dtype="datetime64[h]")
ix = np.arange(59, len(grid)-3)
assert np.array_equal(start, grid[ix]) and raw.shape == (9, 3, 17482, 3)
hour = np.timedelta64(1, "h")
issue = start + hour
now = dst[:-3]
y = np.column_stack([dst[h:h+len(ix)] for h in (1, 2, 3)])
assert np.array_equal(raw[0, 0, :, 0], now)
print("种子", seeds, "　共同起点", len(ix))
print("输入小时起点", start[0], "至", start[-1], "UTC")
print("发布末时    ", issue[0], "至", issue[-1], "UTC")

# %% [markdown]
# ## 2　先平均预报，再给预报打分
#
# 每个起点、每个时效分别平均三次训练的预测值。确定性基线在三个种子下相同。
# 用预测减观测得到误差 $e$。Dst 下跌时，正误差表示预测偏高，低估了负向扰动的强度。
# 试着把下面三个读数相加除以 3，再减去 −406 nT。
# %%
forecast = raw.mean(axis=1)
error = forecast - y
dyn = names.index("gnn_dynamic_obs")
unit = names.index("gnn_identity")
perm = names.index("gnn_dynamic_perm")
k = np.flatnonzero(issue == np.datetime64("2024-05-11T00"))[0]
print(f"\n{issue[k]}Z 发布 → {issue[k]+3*hour}Z 验证，三次 3 h 预报（nT）")
print(raw[dyn, :, k, 2].round(2))
print(f"均值 {forecast[dyn,k,2]:.2f}　观测 {y[k,2]:.2f}　误差 {error[dyn,k,2]:+.2f} nT")

# %% [markdown]
# 对每个时效分别计算 $\mathrm{RMSE}_h=\sqrt{\mathrm{mean}(e_h^2)}$，
# $\mathrm{MAE}_h=\mathrm{mean}(|e_h|)$。RMSE 对大误差更敏感。
# Pearson 相关系数 $r$ 用两列去均值后的内积除以两列的长度之积。
# 综合分 $R=(\mathrm{RMSE}_1+\mathrm{RMSE}_2+\mathrm{RMSE}_3)/3$，越小越好，单位 nT。
#
# 前四行依次为持续性、O'Brien–McPherron 经验模型、岭回归和多层感知机。
# 后五行是无图 GRU、单位图（仅自环）、静态地理图、置换图和实测动态图。
# 置换保留图结构但打乱与站的对应，实测动态图按发报时已完成的观测构图。
# %%
rmse = np.sqrt((error**2).mean(axis=1))
mae = np.abs(error).mean(axis=1)
x0 = forecast - forecast.mean(axis=1, keepdims=True)
y0 = y - y.mean(axis=0)
r = (x0*y0).sum(axis=1) / np.sqrt((x0**2).sum(axis=1) * (y0**2).sum(axis=0))
R = rmse.mean(axis=1)
labels = ["Persist", "OM2000", "Ridge", "MLP", "NoGraph", "Identity", "Geo", "Permute", "Dynamic"]
columns = ["RMSE1", "RMSE2", "RMSE3", "R", "MAE1", "MAE2", "MAE3", "r1", "r2", "r3"]
print("\n列名末位是时效（h）。误差单位为 nT，相关系数 r 无单位。")
print("Model    " + "".join(f"{s:>7}" for s in columns))
for i, label in enumerate(labels):
    row = [*rmse[i], R[i], *mae[i], *r[i]]
    print(f"{label:9}", " ".join(f"{v:6.3f}" for v in row))

# 对比错误顺序。每个种子先打分再平均，得到的是单次训练的平均表现。
each = np.sqrt(((raw[dyn] - y)**2).mean(axis=1)).mean(axis=1)
print(f"动态图集成 R {R[dyn]:.6f} nT，三个单次 R 的均值 {each.mean():.6f} nT")

# %% [markdown]
# ## 3　用同一个钟看谷值
#
# 只看 2024 年 5 月的 **3 h 滚动预报**，按目标小时的起点选月。先在观测列找谷值，
# 对齐这一行的预报。再在预报列独立找谷值。遇到同值取最早时刻。
# %%
goal = start + 3*hour
may = np.flatnonzero((goal >= np.datetime64("2024-05-01")) & (goal < np.datetime64("2024-06-01")))
obs3, pred3 = y[:, 2], forecast[dyn, :, 2]
a = may[obs3[may].argmin()]
b = may[pred3[may].argmin()]
for i in (a, b):
    print(f"发布末 {issue[i]}Z → 目标 [{goal[i]}Z, {goal[i]+hour}Z)")
    print(f"  实测 {obs3[i]:.1f}　预报 {pred3[i]:.1f}　同刻误差 {pred3[i]-obs3[i]:+.1f} nT")
lag = int((goal[b]-goal[a]) / hour)
print(f"两谷值相差 {pred3[b]-obs3[a]:+.1f} nT，预测谷值滞后 {lag} h")

# %% [markdown]
# **为什么差了这么多？** 00Z 的预报给 02–03Z 这个小时，只预报到 −272.2 nT。
# 再过三小时发布的新预报才给出自身谷值。拿两个谷值相减，掩盖了原预报的时间误差。
#
# ## 4　动态图的平均优势有多稳定？
#
# 连续小时常属于同一场磁暴。把日历从 2023 年元旦 00Z 起每 168 小时切一块，
# 起点按输入小时开始时刻入块。保留首尾短块，不把缺失位置压紧。
# 每次有放回抽 105 块，模型共用同一次抽样。对每个时效累加抽中的平方误差与样本量，
# 先开方再平均。对 5,000 个配对差取 2.5% 和 97.5% 分位数。
# %%
block = ix // (7*24)
sizes = np.bincount(block)
B = len(sizes)
draw = np.random.default_rng(20261223).integers(B, size=(5000, B))
n_drawn = sizes[draw].sum(axis=1)
print(f"\n七日块配对检验，ΔR 与 95% 区间。共 {B} 块，首块 {sizes[0]} 行，末块 {sizes[-1]} 行")

def bootstrap_R(m):
    scores = []
    for h in range(3):
        sums = np.bincount(block, weights=error[m, :, h]**2)
        mse = sums[draw].sum(axis=1) / n_drawn
        scores.append(np.sqrt(mse))
    return np.mean(scores, axis=0)

dynamic_R = bootstrap_R(dyn)
intervals = {}
for m in (unit, perm):
    diff = dynamic_R - bootstrap_R(m)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    intervals[m] = (R[dyn]-R[m], lo, hi)
    print(f"Dynamic − {labels[m]}　{R[dyn]-R[m]:+.6f} [{lo:+.6f}, {hi:+.6f}] nT")

# %% [markdown]
# 表中动态图和置换图的 R 都显示为 6.612，保留六位小数才容易看到微小差距。
# 两个区间都跨零。点估计偏向动态图，这段测试资料尚不能稳定区分它与这两个对照。
# 此处按七天一个日历块做补充检验，论文主分析用 48 小时环形块。区间只反映冻结模型下
# 测试时段的抽样波动，未计入重新训练的不确定性。
#
# ## 5　命中 33 场，有几场真的提前？
#
# **事件**要求 Dst 首次达到或低于 −50 nT，且此前连续 24 小时均高于阈值。
# 开头 59 小时没有预报行，补入已核对的越线标记。前 24 小时根本没有越线，
# 因此本期无需猜测 2022 年末的状态。
#
# **触发**只要求当前实测 Dst 高于 −50 nT，集成的三个时效中至少一个不高于阈值。
# 这里复算主文的 24 小时合并警报，触发本身不要求过去一天平静。
# %%
prefix = np.loadtxt(base / "prefix.csv", delimiter=",", skiprows=1, usecols=1, dtype=int)
crossed = np.r_[prefix == 1, dst <= -50]
assert len(crossed) == len(grid) and not crossed[:24].any()
events = [e for e in range(24, len(grid)) if crossed[e] and not crossed[e-24:e].any()]
p = forecast[dyn].astype(np.float32)  # 沿用归档警报判断的数值精度
triggers = ix[(now > -50) & (p.min(axis=1) <= -50)]

def merge(times):
    groups = []
    for t in times:
        if not groups or t - groups[-1][-1] > 24:
            groups.append([])
        groups[-1].append(t)
    return groups

groups = merge(triggers)
print(f"\n−50 nT 首穿 · {len(events)} 场事件，{len(triggers)} 个触发小时，合并后 {len(groups)} 条警报")

# %% [markdown]
# 比较相邻触发，间隔 **恰好 24 小时也合并**。每段最多配一个事件，按时间先后找
# 第一个尚未匹配的事件，用其前 1–3 个小时内最早的触发计时。不能直接用合并段起点。
# 若事件小时起点为 $e$，触发输入小时起点为 $t$，发报在 $t+1$。
# 相对事件小时末提前 $e-t$ 小时，**相对开始仅提前 $e-t-1$ 小时**。
# %%
def match(episodes, onsets):
    used, pairs = set(), []
    for number, group in enumerate(episodes, 1):
        for e in onsets:
            window = [t for t in group if 1 <= e-t <= 3]
            if e not in used and window:
                pairs.append((number, window[0], e))
                used.add(e)
                break
    return pairs

pairs = match(groups, events)
lead_end = np.array([e-t for _, t, e in pairs])
early = int((lead_end - 1 > 0).sum())
hits, alerts = len(pairs), len(groups)
false = alerts - hits
print(f"命中 {hits}/{len(events)}，漏报 {len(events)-hits}，虚警 {false}/{alerts}（{false/alerts:.1%}）")
print("距末时提前 1、2、3 h 的命中数", np.bincount(lead_end, minlength=4)[1:])
print(f"早于事件小时开始 {early}/{len(events)} 场，另有 {hits-early} 场恰在开始时发报")
for _, t, e in pairs:
    if grid[e] == np.datetime64("2024-05-10T19"):
        print(f"发布末 {grid[t+1]}Z → 首穿小时 [{grid[e]}Z, {grid[e+1]}Z)，相对开始提前 {e-t-1} h")

# %% [markdown]
# ## 6　加做一分钟 · 站间同步变化
#
# 另取首穿起点至少相隔 48 小时的 49 场，分别匹配同一 UTC 小时、季节相近的平静对照。
# 每小时用过去 12 个水平磁场差分，至少有 10 个共同有效值且两站都有变化才比较。
# 密度为相关系数至少 0.7 的正边数除以可比较站对数。小表给出窗口平均密度。
# 以事件或对照的小时起点为零，近窗取 −3 至 −1 h 三个小时的起点，远窗取
# −24 至 −15 h 十个起点。近窗最后一小时恰在零点结束。
# %%
density = np.genfromtxt(base / "density.csv", delimiter=",", names=True)
storm = density["storm_pre"] - density["storm_far"]
quiet = density["ctrl_pre"] - density["ctrl_far"]
gap = storm - quiet
print(f"\n网络密度 · {len(gap)} 对，事件增量 {100*storm.mean():.3f}、平静增量 {100*quiet.mean():.3f} 个百分点")
print(f"配对增量差 {100*gap.mean():.3f} 个百分点")

# %% [markdown]
# **思考**　首穿前站间同步增强，为什么不保证预警有效？
#
# 密度比较先选出了未来会越线的事件。真实预警还要面对大量不会越线的时刻，
# 且最后一个近窗读数在首穿小时开始时才齐备。同步增强本身不足以说明因果或提前能力。
#
# 本课只复算归档结果，未重训、重建原站图或模拟实时到报。京都暂定 Dst 可能经事后修订。
# 教学私用，持续性预测等可还原历史指数。来源、供数台站与使用限制见 SOURCES.md。
