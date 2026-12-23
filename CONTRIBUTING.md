# 协作与提交约定（CONTRIBUTING）

本仓库面向课程小组协作与后续扩展。基线 `v1.0-baseline` 对应论文与复核记录冻结时的状态，请勿改写已发布的 tag；后续工作在新分支或新提交上进行。

## 分支与提交

- `main`：随时可交付、可复现的状态。
- 功能分支：`feat/<主题>`（如 `feat/member-roster`、`feat/byline-fill`、`fix/figure-typo`）。
- 提交信息使用祈使句，写明范围：`paper: 填写作者署名与分工`、`slides: 更新第 7 页讲稿`、`figures: 修正图 12 刻度`、`src/physics: 补充说明`。
- 一次提交只做一件事；论文成品与源稿（`paper/pdf`、`paper/docx`、`paper/typst-source`）如需同步修改，请放在同一次提交并在信息中注明。
- 修改 `src/` 中某个模块的代码或表格时，请同时更新该模块的 `README.md` / `RESULTS*.md` 或新增说明，并在 `docs/` 记录核验结果。

## 提交前必做（合规红线）

以下 5 条为硬性约束，提交前请自查（可用文末脚本）：

1. **不含原始观测数据**：不得提交 `hourly.npz`、`hourly_qc.npz`、`hourly_2025.npz`、WDC 原始 CSV/ZIP、BAS 归档、Deep Blue 原始分钟表、SOPHIE 原始目录，以及任何逐时台站序列或可重建完整历史 Dst/AE 的派生大表（`*.npz`、`*.npy`、`*.csv.gz`、`*.pt`、`*.pth`、模型权重包）。
   - 例外：`interactive/source/data.json`、`interactive/source/hourly_check.csv` 与 `paper/typst-source/review/may2024.csv` 等仅覆盖 2024 年 5 月磁暴窗口的派生切片，须保留非商业教学说明与 WDC Kyoto / OMNI2 / WDC Edinburgh 致谢。
2. **不含嵌套压缩包**：不提交 `*.zip`（`evidence-full.zip`、`evidence-part-01~04.zip`、教师评阅包、答辩与源文件包、`quicklab.zip` 等大包一律离线分发）。
3. **不含字体二进制**：`.ttf/.otf/.ttc/.woff/.woff2` 一律不入库，字体请在本机安装。
4. **单文件 ≤ 25 MB，仓库总量 < 80 MB**：新增插图请优先用矢量 PDF 与必要 PNG；大表只放汇总指标，不放逐时明细。
5. **不含密钥与本机路径**：不得出现 token、密码、私钥、`/Users/<name>`、`/home/<name>` 或 Orca 等工具的会话路径与内部 ID。

## 署名与成员信息

- 论文与课件中的作者署名栏**当前保持留空**，这是基线状态，不是遗漏。
- 填写署名时，请同时核对：姓名、学号、成员分工、课程关于 AI 辅助的说明要求；Word 版请另存并重新导出署名版 PDF，复查分页。
- 建议在 `README.md` 末尾新增「小组成员与分工」小节，与论文署名保持一致。
- 修改 `paper/typst-source` 后重新生成 PDF/DOCX 时，请保留原未署名成品或在新 tag 中说明差异。

## 修改数据、图表与代码

- `figures/` 由 `paper/typst-source/review/plots` 与制图脚本生成；更新插图请同时更新 `figures/图号对照表.tsv` 与 `SHA256SUMS`（如适用）。
- `src/<模块>/tables/` 只放汇总指标与事件/预警台账；逐时误差、预测值与权重留在离线复现包。
- 新增模块请沿用现有结构：`README.md`、`RESULTS*.md`、源码、`tables/`，并在 `src/README.md` 与 `docs/module-reports/` 中登记。
- 离线复算脚本（`verify.py`、`test_*.py`、`audit/verify_all.py`）依赖离线复现包中的大文件时，请在 README 中明确所需文件，不要让脚本静默失败。

## 提交前自检脚本

在仓库根目录执行：

```sh
# 1) 原始数据 / 权重 / 逐时大表
git ls-files | grep -Ei '(^|/)(hourly|omni|year_2025|forecast)[^/]*\.(npz|npy|csv\.gz)$|\.(npz|npy|pt|pth|csv\.gz|zip)$' && echo "✗ 违规文件" || echo "✓ 无原始数据/权重/压缩包"
# 2) 字体二进制
git ls-files | grep -Ei '\.(ttf|otf|ttc|woff2?)$' && echo "✗ 含字体" || echo "✓ 无字体二进制"
# 3) 大文件
git ls-files -z | xargs -0 stat -f '%z %N' | awk '$1>25*1024*1024{print "✗",$0}'; du -sh .
# 4) 密钥与本机路径
git grep -nIE '/(Users|home)/[A-Za-z0-9._-]+|orca_?session|PRIVATE[ ]KEY|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{24,}' -- . && echo "✗ 命中敏感模式" || echo "✓ 无敏感路径/密钥"
# 5) 原始地磁台站序列关键词（应仅出现在文档说明中）
git grep -nI 'hourly_qc\.npz' -- . | head
```

## 报告问题与扩展

- 复现差异：请说明操作系统、Python/NumPy 版本、使用的离线包版本与 SHA-256，并附最小复现命令。
- 扩展实验：请先写清事前约定（对照、指标、阈值、分块与抽样方式），再运行与记录，避免事后择优。
- 结论表述：档案回放不等于实时预警；单次磁暴个例不能证明实时能力；跨目标（Dst 与 AE）不可按绝对误差排名。
