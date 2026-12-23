# 课程论文源材料

仅供本课程教学和研究复核。请按各来源的许可及署名要求使用，不授予第三方资料新的使用权。资料出处、制图过程和使用边界见 review/PLOT_SOURCES.md、review/plots-provenance.tsv 及补充材料中的致谢。对照表中的 evidence 路径指配套实验复现包，排版时不依赖它。

## 解压后离线重建

使用 Python 3.10 或更高版本的标准库，以及 PATH 中的 Typst。打包时的排版器为 typst 0.15.1 (unknown commit)。请准备原稿使用的宋体 Songti SC、苹方 PingFang SC、Helvetica Neue、STIX Two Text 与 STIX Two Math 字体。其他字体可能导致换行和分页变化。包内不带字体、程序依赖或四份成品文档。

在解压出的“终稿源材料”文件夹运行下列命令。脚本也可以从任意工作目录按其实际路径调用。

    python3 build.py --verify

脚本先按 SHA256SUMS 核验原有文件，再在临时副本中由源文件重绘 29 幅插图，最后排版四份文档。不会读取已附的插图 PDF 来替代重绘，不联网、不训练模型。结果在 output 文件夹。需要加入署名时，把“姓名”换成实际署名并选择新的输出目录。

    python3 build.py --author "姓名" --out output-with-name

默认署名留空。署名传给 Typst 的 --input author= 参数，仅在原稿设有署名栏的文档显示。改过源码后可省略 --verify。输出目录必须尚不存在。亦可在 review 文件夹中使用已有插图单独执行 typst compile --input author= paper.typ，其他三个入口同理。

## 文件说明

- review/paper.typ 为主论文，supplement.typ 为补充材料，brief.typ 为研究摘要，oral.typ 为答辩备忘。各节按其引用关系保留。
- review 中的插图 PDF 与同名 Typst 图源一一对应。绘图和表格数据在 review/plots 及 review/may2024.csv，核对摘录为 review/main-check.txt。保留 19 份 *-plan.md 决策记录。
- 底图为 Natural Earth 的 1:110m 陆地轮廓 ne_110m_land，文件为 review/plots/land.geojson。项目网站 https://www.naturalearthdata.com/ ，使用说明 https://www.naturalearthdata.com/about/terms-of-use/ 。图形表示陆地轮廓。
- SHA256SUMS 涵盖除清单自身以外的归档文件。校验与重建只能确认材料和排版可用，不能替代对观测来源及科学结论的独立核验。
