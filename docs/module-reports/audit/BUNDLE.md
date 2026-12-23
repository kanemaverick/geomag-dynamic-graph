# 本地交付操作

## 一次完成组包和验收

在已确认来源可信的证据根目录运行。目标必须位于源目录外且尚不存在，每次使用新的名字。脚本只按已审阅模块清单取文件，不搜研究根目录。ZIP 处理仅用 Python 标准库，完整验收另需 NumPy 和 pandas。当前环境可用 python3，下列 python 在 Windows 也可换成 py -3。全程单进程，无需联网。

```sh
python -B audit/bundle.py --output ../distribution/release-26
python -B audit/bundle.py --verify ../distribution/release-26
```

第一条先净化、重建派生清单和根哈希，再生成 ZIP，按实际字节数确认每个分包严格小于 45,000,000 字节。完整包和所有分包分别解压到独立位置，逐文件、逐摘要核对，检查大小写、同名、路径与跨包重复，最后从分包合并目录执行 `audit/verify_all.py` 并复查未改变文件。第二条只复验所有 ZIP、外部说明和校验清单，若仍留有合并目录也校验该目录，不重训或重跑统计。组包耗时以终端 elapsed 为准。

- `evidence-full.zip` 内仅有 `evidence/`。另有 `evidence-part-01.zip` 等独立标准 ZIP，各含不重复的路径。默认优先按整个顶层模块分组。单个模块自身装不进一个分包时才依次移出最大文件，让其余文件保留在一起，单文件本身超限会明确报错。
- `DELIVERY.txt` 与 `SHA256SUMS.txt` 放在 ZIP 外，包含各包摘要、字节数、所属模块、解压、单行合并及验收办法。分包不能二进制拼接。选择完整包或全套分包之一，同时保留两份说明。不同批次不可混用。
- `evidence/` 是分包实解目录，`verify.log` 是本机验收记录，均无需重复附送。只有完整验收成功才写出 `DELIVERY.txt`。失败的输出目录不作交付。Windows 建议使用较短的目录名。
- 从已验收的干净 evidence 重打时，脚本先验证目录和原清单后保留这些字节。原始工作区与已净化副本必须分开。ZIP 固定时间、排序和压缩设置，同版本 Python 和 zlib 下可检验逐字节一致，跨压缩库版本以解出后的根清单为准。

## 下一批已封存模块

1. 只从原始证据根更新，经确认封存后再核对该模块的输入、许可、时间和代码。新增独立复算文件放在 audit。将模块名与只读检查命令元组按已有格式加到 `packcheck.py` 的 `ADDED_CHECKS`，例如以模块名为键、以 `("audit/new_check.py",)` 为值。组包和快检共用此登记。每次先确认脚本不会改写输入、加载原始台站或重新训练。
2. 对新的二进制文件逐个审阅。若有 NPZ、嵌套 ZIP 或特殊清单，参照现有数组字段与结构检查加白名单。纯 SHA 字符串映射的 checksums.json 另登记到 SIMPLE_DIGESTS。原始观测指纹和历史训练摘要保持原值。单独运行新增检查及 `python -B audit/package.py --plan` 做预检。
3. 再以新的输出目录执行上面的两条命令。未封存的模块不会自动收录。完整用户复算入口为解出 evidence 后运行 `python -B audit/verify_all.py`。许可、署名和重建条件见 [复现清单](REPRODUCE.md) 与[增补记录](ADDITIONS.md)。

### 本版核验范围

本版固定 26 个模块。无历史组与延迟组共同由 `audit/common_alerts.py` 核验。逐场配对见 `audit/blind_pairs.py`，严格早报机会见 `opportunity/verify.py` 和 `audit/opportunity_check.py`，ABG 冻结权重扰动的离线复算在 `audit/abg.py`。合并后运行 `python -X utf8 -B audit/verify_all.py`，先核对根清单和保护性扫描，再顺序执行 31 项离线检查。只在研究工作副本中使用带 `--write` 的导表命令，勿在交付副本中覆盖表或混入其他批次分包。

在原证据根更新同结构归档时，先检查两组 `checksums.json` 已封存，执行 `python -B audit/common_alerts.py --write` 可重算 common_alerts、common_rates、common_graph 三表。更新后请同步核对逐场配对、结论和运行记录，改用新输出目录。本脚本不替代数据授权或原始训练。
