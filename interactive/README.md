# 2024 年 5 月磁暴离线交互图（interactive/）

| 路径 | 内容 |
|---|---|
| `05_磁暴交互图.html` | 单文件离线交互图，双击用浏览器打开即可，断网可用；由 `source/data.json` 等源文件构建的成品 |
| `source/` | 交互图源码：`page.html`、`style.css`、`replay.js`、`build.py`、`graphs.py`、`test.cjs`、`README.md`、`audit.json`、`data.json`、`hourly_check.csv`、`browser.log` |

## 使用

- 打开后默认停在 2024-05-10 18 UTC（43 个有效台站、903 个有效站对、417 条正边，密度 46.2%）。
- 点击「实测谷值」查看 05-11 03 UTC 实测 Dst = −406 nT 与同刻三小时预报 −272.2 nT（误差 +133.8 nT）；再点「预测谷值」可见预测曲线到 06 UTC 才达自身最低值 −385.7 nT。
- 键盘：左右键逐小时，Home / End 首末时刻，Esc 清除选中台站；播放不自动循环。

## 数据范围与合规

- `source/data.json`（275 KB）与 `source/hourly_check.csv`（145 行）仅包含 **2024-05-09 01 UTC 至 05-15 00 UTC 的 144 个验证末时**（及首帧前 12 小时），是论文允许保留的五月磁暴窗口派生切片；不含原始台站序列、完整历史 Dst/AE 序列或模型权重。
- 交互图内已包含非商业研究与教学说明，以及 WDC Edinburgh（英国地质调查局）及各供数台站、INTERMAGNET、WDC Kyoto（暂定 Dst）、NASA SPDF OMNI2、Natural Earth 底图的致谢；未使用 SuperMAG 台站序列。
- 历史回放假设小时末即可取得当时观测，未模拟发布延迟或版本修订；单次磁暴不能验证实时预警能力。

## 重建与校验

在 `source/` 目录内（Python 3.9+ 标准库即可）：

```sh
python3 -B build.py            # 从 data.json 重建单文件网页
python3 -B build.py --check    # 校验已有成品
```

`graphs.py` 用于从获准的台站小时数据重算 144 帧网络（需要原始数据，公开仓库不含）；`test.cjs` 为本地浏览器回归检验（需 Node.js、Playwright 与 Chromium）。详见 `source/README.md`。
