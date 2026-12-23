# aecheck 复核说明

结论与来源见 [RESULTS_ZH.md](RESULTS_ZH.md)。本目录仅包含核验材料，未改写 BAS、OMNI、模型和冻结实验。

## 只查证据包

在本目录用 Python 3 标准库即可核对 144 个月的日历分母、逐年和分段加总、版本覆盖、差异统计以及三份独立序列摘要的一致性。此检查验证表间关系，本身不能替代对冻结源文件的复算。

```sh
shasum -a 256 -c SHA256SUMS
python3 -B aecheck/verify_tables.py .
```

如有 NumPy，还可离线运行六项合成测试。包括闰日、时标与标签错位、错误散列、重复记录、空小时、部分缺测、正负半整数、移位和差值阈值。

```sh
python3 -B aecheck/test_ae.py -v
```

## 对原档复算

在独立工作目录中放入本包的 `aecheck/` 子目录，并只读提供原工作区的 `raw/omni/omni2_1997.dat` 至 `omni2_2008.dat` 和 `processed/polar.npz`。文件哈希须匹配 `aecheck/frozen.json`。清单来自同项目 `evidence/basdata/omni_sources.json` 及 `interface.json`，交付版移除本地文件时间并重算清单哈希，原清单指纹保存在 `original_source_manifest_sha256`。脚本不会重新下载或修改 NASA 资料。实测使用 Python 3.13.7、NumPy 2.3.3 和 curl，按年运行，CPU 单线程，不需要 GPU。京都缓存在 `aecheck/best/`，建议另留 500 MB。若已有本次缓存及其同名 .json 记录，下载脚本会先验哈希并复用。两项下载串行执行。

```sh
python -B aecheck/acquire.py
python -B aecheck/version.py
python -B aecheck/compare.py
python -B aecheck/scalar.py
python -B aecheck/rounding.py
python -B aecheck/verify_tables.py aecheck/audit
```

- `acquire.py` 仅取公开 HAPI Best Available 年度 WDC 记录和三份元数据，`version.py` 只请求时间及数字版本。每次请求上限 366 天，下载速率上限 1500 KiB/s，成功后等 4 秒，异常即停，不自动重试。遇访问挑战或权限提示请停止。年度 WDC 行的处理级别若变化，脚本会整批报错以提示版本已变，绝不筛掉不同版本的时段。
- `compare.py` 在原文件上核对冻结哈希、时标、填充值和指数并生成主表。新结果输出到 `aecheck/audit/`。源站可能更新，复算先逐年比对 `kyoto_sources.json` 和 `version_sources.json` 的文件指纹，URL、时间范围、字节数也应复核。元数据终止时间和下载时间可能变化。
- `scalar.py` 单独按 UTC 日期时间键对齐，用空白分列及十进制数复算 AE。按年度、按时序对每种来源累加 ASCII 行 `YYYYMMDDHH,整数值` 和一个 LF，缺失写 `NA`，输出 SHA-256。`rounding.py` 检查先平均再取整和先取整再作差的影响。它要求当年分钟完整。
- `verify_tables.py` 只针对当前实测结果，使用纯标准库复核各表。若公开档案日后更新，保留原包和新输出各自的指纹，核实变动后再解释差异。
- 可选的 `documents.py` 只抓取官方页面和版本文档来记录指纹，需安装 curl 和 pdftotext。在另外的空目录运行，输出 `document_sources.json`。其中的文字出现标记仅用于定位，具体含义以文档上下文为准。NASA 两份文档使用项目已存并重验 SHA-256 的文件。

## 表格约定

- `comparison.csv` 按原实验分段及全期汇总。`yearly.csv` 和 `monthly.csv` 使用同一组列。主比较为冻结 OMNI2 减京都行末小时值。字段 `compared` 仅统计双方有效的小时，`abs_gt_1` 严格大于 1 nT。缺测、分钟不全、整小时无分钟分别统计。复算误差 `recalc_hour_diff` 比较京都行末值与分钟复算值，`differs_from_even` 检验改用半数取偶的影响。
- `alignment.csv` 对齐 OMNI2 的 t 和京都的 t 加 `kyoto_offset_h`，截去分段两端无法配对的小时。0 是按官方时标约定确定的主对齐，±1 仅作诊断。`rounding.csv` 的有符号差为 AE 小时值减去 AU 和 AL 两个小时值之差。
- `edition_counts.csv` 中 AO 仅检查京都行序和版本，未与 OMNI2 作数值比较。`version_counts.csv` 每个时标只计一次，四个指数共用该版本。`scalar.csv` 提供三种 AE 年度序列的摘要，`run.log` 为实际主流程、独立复算和测试的输出摘录。
