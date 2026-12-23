#import "design.typ": *
#titleline("S11",[数据许可、完整致谢与计算工具])
#sub[数据范围与再利用]
#block[
#set text(size:10.45pt)
#set par(leading:0.65em)
地面台站小时均值及亚暴分钟均值由各观测台与英国地质调查局运营的 World Data Centre for Geomagnetism, Edinburgh 提供。感谢 INTERMAGNET 及参与单位。根据 #link("https://wdc.bgs.ac.uk/usage")[WDC 数据使用说明]，原始地面数据用于科研，其他用途须核对相应台站条款。地图陆地轮廓取自 #link("https://www.naturalearthdata.com/about/terms-of-use/")[Natural Earth 公共领域数据]。感谢 NASA GSFC/SPDF、OMNIWeb、各卫星任务及 J. H. King 与 N. E. Papitashvili 提供数据汇编，感谢 WDC for Geomagnetism, Kyoto，Kakioka（JMA）、Honolulu 与 San Juan（USGS）、Hermanus（RSA）、Alibag（IIG）等供数台站及 NiCT。

Forsyth、Lazzeri 与 Samsonov 的 #link("https://doi.org/10.5522/04/25671921.v1")[SOPHIE EPT80 目录] 按 #link("https://creativecommons.org/licenses/by-nc-sa/4.0/")[CC BY-NC-SA 4.0] 使用。筛选、配对与时期汇总均为本研究所作，源自该目录的改编数据沿用相同许可。Vidal-Luengo 与 Moldwin 的 #link("https://doi.org/10.7302/keks-rg16")[动压脉冲事件档] 按 #link("https://creativecommons.org/licenses/by-nc/4.0/")[CC BY-NC 4.0] 用于非商业课程研究。本研究对数据的改动包括对齐、差分、构图、预测和事件统计。原始观测请从数据发布方取得。

极区实验使用 Shore、Freeman 和 Gjerloev 通过 British Antarctic Survey 的 Polar Data Centre 发布的 #link("https://doi.org/10.5285/4013dcb3-5151-44ae-9bae-885943139600")[第二版分箱观测]。本研究按站汇总后作小时预报。Contains public sector information licensed under the #link("https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/")[Open Government Licence v3.0].]
#sub[SuperMAG 及协作台网]
#note[下文保留 37 个地面观测文件共同的英文致谢，该清单对应动压事件档案。极区二次利用另见上文数据集出处。]
#block(width:100%,inset:(left:3.3mm),stroke:(left:0.6pt+hair))[
#set text(font:roman,size:10.45pt,lang:"en")
#set par(first-line-indent:0pt,leading:0.73em,justify:false)
#text(read("plots/supermag_acknowledgements.txt").trim().replace(regex("\s+")," "))
]
#sub[指数版本与使用范围]
#block[
#set text(size:10.3pt)
#set par(leading:0.65em)
京都指数按#link("https://wdc.kugi.kyoto-u.ac.jp/wdc/Sec3.html")[使用条款]用于非商业科学分析。附表中部分预测与差值可还原历史指数，供课程复核，未赋予第三方数据新的许可。按京都#link("https://wdc.kugi.kyoto-u.ac.jp/wdc/pdf/AEDst_version_def_v4.pdf")[版本说明]，暂定 Dst 回算可用当月五个国际最静日确定基线与太阳静日变化，最终 Dst 按年处理。过去时刻的归档值可能已受其后观测影响。对模型做未来扰动测试无法排除这一上游影响。]
#sub[实验、写作和责任范围]
#block[
#set text(size:10.45pt)
#set par(leading:0.73em)
研究问题和原始方案由课程项目提出。实验使用 Python、NumPy、SciPy、scikit-learn、PyTorch 与 CUDA 等工具。按 AutoResearch 的验证、记录和回退流程比较候选设置。AI 助手（Codex、Gemini、Claude）参与检索、实现、翻译、图表与文字整理。本文报告实际程序输出，不将语言模型的判断计为实验数据或独立同行审稿。排版使用 Typst。各模块依赖与随机种子以随附运行记录为准。

写作流程参考 Kassis T, Agarwal V, He Y, Patel D, Brueckner A M. #emph[Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents]. 2026. #link("https://arxiv.org/abs/2609.00065")[arXiv:2609.00065]。]
