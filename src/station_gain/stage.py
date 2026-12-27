"""Dst 阶段代理（stage proxy），纯 numpy、因果、无外部 I/O。

本模块只做基于固定阈值的阶段分层，不声称识别地磁暴的物理起始，
也不把输出 0/1/2 当作真实物理相位标签。所有判断只使用当前时刻及过去
6 小时的历史，不使用未来值，不做插值、前向填充或外部数据访问。

时间约定
--------
输入按等间隔采样（通常为 1 小时）。索引 t 表示当前时刻，t-6 和 t-3
分别为 6 小时前和 3 小时前。若输入不是小时分辨率，本模块仍按“采样点
索引差”解释窗口，因此调用方应保证采样间隔与“6 小时/3 小时”一致。

规则（固定阈值，单位 nT）
------------------------
对 t >= 6，且窗口 dst[t-6 : t+1] 内全部为有限值：
    drop6 = dst[t-6] - dst[t]   # 过去 6 小时净降幅，正数表示 Dst 下降
    drop3 = dst[t-3] - dst[t]   # 过去 3 小时净降幅，正数表示仍在下降

0 = 未见明显净降：drop6 < 10
1 = 已有扰动：drop6 >= 10，但未满足下面的“持续加深”条件
2 = 持续加深：满足以下任一条件
    (a) drop6 >= 10 且 drop3 >= 10
    (b) drop6 >= 20 且 drop3 > 0

- 阈值 10 nT：6 小时净降幅达到 10 nT 视为已有扰动；3 小时净降幅达到
  10 nT 视为近期仍在明显加深。
- 阈值 20 nT：6 小时净降幅达到 20 nT 视为强净降幅；若 3 小时仍在下降
  （drop3 > 0），则判为持续加深。
- 边界均按上述 >= / > 包含处理。
- 若 t < 6，或 dst[t-6 : t+1] 中存在 NaN/Inf（历史不足或不完整），
  该位置输出 -1。缺失不插值；后续只有重新拥有完整 6 小时窗口时才恢复判断。

输出
----
与输入等长的一维整数数组，元素为 -1、0、1、2。
"""

import numpy as np

_QUIET_DROP6_NT = 10.0
_DEEPEN_DROP3_NT = 10.0
_STRONG_DROP6_NT = 20.0


def phase(dst):
    """返回与 Dst 序列等长的因果阶段代理标签数组（-1/0/1/2）。

    参数
    ----
    dst : array-like
        一维 Dst 时间序列，按等间隔采样（通常为 1 小时）。

    返回
    ----
    numpy.ndarray
        一维 int64 数组，长度与输入相同；0=未见明显净降，1=已有扰动，
        2=持续加深，-1=历史不足或窗口不完整。
    """
    x = np.asarray(dst, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("dst must be a one-dimensional sequence")

    n = x.shape[0]
    out = np.full(n, -1, dtype=np.int64)
    if n < 7:
        return out

    # 用非有限值的前缀和判断每个 7 点窗口是否完整，避免插值或前向填充。
    bad = (~np.isfinite(x)).astype(np.int64)
    bad_prefix = np.empty(n + 1, dtype=np.int64)
    bad_prefix[0] = 0
    bad_prefix[1:] = np.cumsum(bad)

    t = np.arange(6, n, dtype=np.int64)
    bad_in_window = bad_prefix[t + 1] - bad_prefix[t - 6]
    valid = bad_in_window == 0

    if not np.any(valid):
        return out

    # 只对完整窗口计算，保证结果只依赖 t-6、t-3、t 及其间历史，不使用未来值。
    tv = t[valid]
    drop6 = x[tv - 6] - x[tv]
    drop3 = x[tv - 3] - x[tv]

    quiet = drop6 < _QUIET_DROP6_NT
    deepening = (
        ((drop6 >= _QUIET_DROP6_NT) & (drop3 >= _DEEPEN_DROP3_NT))
        | ((drop6 >= _STRONG_DROP6_NT) & (drop3 > 0.0))
    )

    labels = np.ones(tv.size, dtype=np.int64)
    labels[quiet] = 0
    labels[deepening] = 2
    out[tv] = labels
    return out
