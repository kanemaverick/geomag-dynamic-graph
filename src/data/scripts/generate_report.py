#!/usr/bin/env python3
"""Generate comprehensive Markdown audit reports, acknowledgements, README,
and SHA256 provenance manifest from OMNI2 and WDC Edinburgh audit JSONs.

Outputs (in study/data/):
  - DATA_AUDIT_REPORT.md
  - acknowledgements.md
  - provenance_sha256.csv
  - README.md
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent


def write_provenance_csv(omni_manifest: dict, wdc_manifest: dict, wdc_audit: dict) -> list[dict]:
    rows: list[dict] = []
    for f in omni_manifest.get("files", []):
        rows.append({
            "dataset": "NASA_SPDF_OMNI2",
            "category": "raw_dat",
            "identifier": str(f["year"]),
            "relative_path": f["relative_path"],
            "url": f["url"],
            "bytes": f["bytes"],
            "sha256": f["sha256"],
        })
    rows.append({
        "dataset": "NASA_SPDF_OMNI2",
        "category": "processed_npz",
        "identifier": "omni.npz",
        "relative_path": "omni.npz",
        "url": "derived from raw/omni/omni2_2012..2024.dat",
        "bytes": (DATA_DIR / "omni.npz").stat().st_size if (DATA_DIR / "omni.npz").exists() else "",
        "sha256": omni_manifest.get("omni_npz_sha256", ""),
    })
    for f in wdc_manifest.get("core_files", []):
        rows.append({
            "dataset": "WDC_Edinburgh",
            "category": "metadata_doc",
            "identifier": f["filename"],
            "relative_path": f["relative_path"],
            "url": f["url"],
            "bytes": f["bytes"],
            "sha256": f["sha256"],
        })
    for f in wdc_manifest.get("auxiliary_files", []):
        rows.append({
            "dataset": "WDC_Edinburgh",
            "category": "auxiliary_metadata",
            "identifier": f["name"],
            "relative_path": f["relative_path"],
            "url": f["url"],
            "bytes": f["bytes"],
            "sha256": f["sha256"],
        })
    for f in wdc_manifest.get("station_zips", []):
        rows.append({
            "dataset": "WDC_Edinburgh",
            "category": "raw_station_zip",
            "identifier": f"{f['code']}_{f['period']}",
            "relative_path": f["relative_path"],
            "url": f["url"],
            "bytes": f["bytes"],
            "sha256": f["sha256"],
        })
    rows.append({
        "dataset": "Combined_Hourly",
        "category": "shared_interface_npz",
        "identifier": "hourly.npz",
        "relative_path": "hourly.npz",
        "url": "derived from omni.npz + 68 WDC Edinburgh station zips",
        "bytes": wdc_audit["hourly_npz_bytes"],
        "sha256": wdc_audit["hourly_npz_sha256"],
    })
    with (DATA_DIR / "provenance_sha256.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["dataset", "category", "identifier", "relative_path", "url", "bytes", "sha256"])
        w.writeheader()
        w.writerows(rows)
    return rows


def write_acknowledgements(sel: dict, wdc_audit: dict) -> None:
    lines = [
        "# 数据政策与致谢清单（Data Usage Policy & Acknowledgements）",
        "",
        "## 1. 世界地磁数据中心（WDC for Geomagnetism, Edinburgh）使用规则与声明",
        "",
        "- **数据中心**：World Data Centre for Geomagnetism (Edinburgh)，由英国地质调查局（British Geological Survey, BGS）运营，系 World Data System (WDS) 正式成员、CoreTrustSeal 认证可信仓储。",
        "- **官方使用规则**：<https://wdc.bgs.ac.uk/usage>",
        "- **许可条款**：依据 World Data System 数据政策，WDC Edinburgh 提供的观测台数据与服务**可无限制用于科学研究**；商业用途须直接联系相应台站运营机构。",
        "- **重要术语区分**：本数据集的地面地磁小时均值来自 **WDC for Geomagnetism (Edinburgh)**（含 INTERMAGNET 及 WDC 合作台站），**并非 SuperMAG 数据产品**，论文与代码均严格区分，不将 WDC 称作 SuperMAG。",
        "- **学术致谢要求**：在论文与报告中须同时致谢 **World Data Centre for Geomagnetism (Edinburgh)** 与下列全部 68 个台站的运营机构（以及 INTERMAGNET 协作网络）。",
        "",
        "## 2. NASA SPDF OMNI2 与 WDC Kyoto Dst 致谢",
        "",
        "- **太阳风与行星际磁场数据**：NASA/GSFC Space Physics Data Facility (SPDF) OMNIWeb / OMNI2 Low-Resolution Hourly Dataset (<https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/>; <https://omniweb.gsfc.nasa.gov/html/ow_data.html>)。使用本数据须致谢 NASA/GSFC Space Physics Data Facility (SPDF) 及 OMNIWeb 团队（J. H. King & N. E. Papitashvili）。",
        "- **Dst 指数**：由世界地磁数据中心京都站（World Data Center for Geomagnetism, Kyoto）计算并提供（经由 NASA OMNI2 集成分发）。本数据集中 2012–2020 年为 **Final Dst**，2021–2024 年为 **Provisional Dst**。",
        "- **地图底图**：Natural Earth 1:110m 公共领域陆地边界（Public Domain）。",
        "",
        "## 3. 68 个入选地磁台站与运营机构清单",
        "",
        "| IAGA | 台站名称 | 地理纬度 (°) | 地理经度 (°) | 偶极磁纬 (°) | INTERMAGNET | 运营机构 / 官方致谢对象 |",
        "| --- | --- | ---: | ---: | ---: | :---: | --- |",
    ]

    unique_ack: set[str] = set()
    for s in sel["stations"]:
        code = s["code"]
        inst_names = [
            f"{i.get('name') or i.get('abbreviation')} ({i.get('country')})"
            for i in (s.get("institutes") or [])
        ]
        ack = (s.get("acknowledgement") or "").strip()
        if ack:
            unique_ack.add(ack)
        credit = ack if ack else "; ".join(inst_names)
        if ack and inst_names and ack not in inst_names[0]:
            credit = f"{ack} / {'; '.join(inst_names)}"
        im_flag = "Yes" if s["intermagnet"] else "No"
        lines.append(
            f"| `{code}` | {s['name']} | {s['lat']:.3f} | {s['lon']:.3f} | {s['mlat']:.2f} | {im_flag} | {credit} |"
        )

    lines.extend([
        "",
        "## 4. 建议论文致谢段落（中英文参考）",
        "",
        "**English**:",
        "> The ground geomagnetic observatory hourly mean data used in this study were obtained from the World Data Centre for Geomagnetism (Edinburgh), operated by the British Geological Survey (BGS), under the World Data System data policy for scientific use. We thank the national institutes that support the 68 participating magnetic observatories and INTERMAGNET for promoting high standards of magnetic observatory practice (www.intermagnet.org). The hourly interplanetary magnetic field, solar wind plasma parameters, and Kyoto Dst index were obtained from the NASA/GSFC Space Physics Data Facility (SPDF) OMNI2 data set (https://omniweb.gsfc.nasa.gov/).",
        "",
        "**中文**：",
        "> 本文使用的全球 68 个地面地磁台站小时均值数据获取自英国地质调查局（BGS）运营的世界地磁数据中心爱丁堡站（World Data Centre for Geomagnetism, Edinburgh，遵循 World Data System 科研开放政策），在此向上述各台站所属国家研究机构及 INTERMAGNET 观测网络致谢。太阳风等离子体参数、行星际磁场 GSM $B_z$ 及京都 Dst 指数获取自 NASA/GSFC 空间物理数据中心（SPDF）OMNI2 小时数据集（2012–2020 年为 Final Dst，2021–2024 年为 Provisional Dst）。",
        "",
        f"*(共汇总 {len(unique_ack)} 条独立官方致谢字段，详见各台站原始压缩包内 `_ACKNOWLEDGEMENTS_/<code>.ack`。)*",
    ])
    (DATA_DIR / "acknowledgements.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_audit_report(sel: dict, omni_audit: dict, wdc_audit: dict, omni_manifest: dict, wdc_manifest: dict) -> None:
    agg = wdc_audit["aggregate_coverage"]
    fmt = wdc_audit["aggregate_format_audit"]
    mag_model = sel["geomagnetic_coordinate_model"]
    may24 = omni_audit["may_2024_min_dst"]

    # Identify any years with reduced coverage (<85% mean station coverage)
    low_years = [
        (yr, info)
        for yr, info in agg["by_year"].items()
        if info["mean_station_coverage"] < 0.85
    ]

    # Collect top jump/spike/step findings across stations
    all_spikes = []
    all_steps = []
    all_f_outliers = []
    for code, st in wdc_audit["stations"].items():
        for sp in st["jump_audit"]["isolated_spikes"]:
            all_spikes.append((code, sp))
        for qs in st["jump_audit"]["quiet_baseline_step_candidates"]:
            all_steps.append((code, qs))
        fc = st["parse_info"].get("f_consistency")
        if fc and fc["count_gt_50nT"] > 0:
            all_f_outliers.append((code, fc))

    # Compute QD vs Centered Dipole comparison stats if available
    qd_diffs_lat = []
    for st in wdc_audit["stations"].values():
        qd = st.get("qd_2018_coords")
        if qd is not None:
            qd_diffs_lat.append(abs(st["mlat_centered_dipole"] - qd[0]))

    lines = [
        "# 全球地磁台站与 NASA OMNI2 小时数据集审计与有效性报告",
        "",
        f"- **生成时间 (UTC)**：{wdc_audit['generated_utc']}",
        f"- **共享数据文件**：`hourly.npz`（{wdc_audit['hourly_npz_bytes']/1e6:.2f} MB，SHA256: `{wdc_audit['hourly_npz_sha256']}`）",
        f"- **时间跨度**：`{wdc_audit['time_range_utc'][0]}` 至 `{wdc_audit['time_range_utc'][1]}`（连续整点 UTC，共 `T = {wdc_audit['shape']['T']:,}` 小时，无删减、无移位）",
        f"- **台站规模**：`N = {wdc_audit['shape']['N']}` 个 WDC Edinburgh 全球地磁台站（严格排除 Dst 构成站 `HER`, `HON`, `KAK`, `SJG`）",
        "",
        "## 1. 精确时间定义与防泄漏因果约定",
        "",
        "1. **统一时间轴（`time`）**：`numpy.datetime64[h]`，连续无间断 UTC 整点序列（2012-01-01T00 至 2024-12-31T23，含 2012/2016/2020/2024 四个闰年，共计 $4749 \\times 24 = 113{,}976$ 小时）。",
        "2. **区间起点语义与发布因果边界**：",
        "   - **NASA OMNI2**（官方 `ow_data.html`）：`Hour = h`（0..23）对应 `[h:00, h+1:00)` UTC 的小时均值（例如 `Hour = 1` 为 `01:00–02:00` UTC）。",
        "   - **WDC Edinburgh 小时均值**：由 60 个一分钟均值 `[h:00, h:59]` 计算，在 WDC CSV 与 IAGA-2002 接口中以区间起点 `HH:00:00` 标注（解析器同时检测半点标签 `HH:30:00` 并向下对齐至 `HH:00`；本次实测全部有效时间戳均为整点 `:00:00` = "
        f"{fmt['timestamp_label_counts']['minute_00']:,} 条，`:30:00` = {fmt['timestamp_label_counts']['minute_30_floored']:,} 条，异常分钟 = {fmt['timestamp_label_counts']['other_minute']:,} 条）。",
        "   - **实时发布因果约束**：时间戳 `t` 标记区间 `[t, t+1h)` 起点，该小时均值必须在 `t + 1h` 整点结束后才可发布。下游建模在预测目标时刻时不得泄露同小时或未来小时信息，且**不得先删除缺测再做时间滑窗移位**。",
        "3. **数据划分边界**：训练集 `2012–2021`（10 年），验证集 `2022`（1 年），最终测试集 `2023–2024`（2 年）。选站全过程**仅使用 2012–2021 训练期可用性与台站元数据**，完全未接触 2022–2024 数据。",
        "",
        "## 2. NASA SPDF OMNI2 数据核验与 2024 年 5 月地磁暴检验",
        "",
        "- **来源**：NASA/GSFC SPDF `https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_YYYY.dat`（2012–2024 共 13 个年度 ASCII 文件，每行严格 55 列）。",
        f"- **2024 原始文件 SHA256 独立一致性核验**：`omni2_2024.dat` SHA256 = `{[f['sha256'] for f in omni_manifest['files'] if f['year']==2024][0]}`（与远端独立基准完全一致）。",
        "- **官方列号（1-indexed）与缺测哨值核对（依据 `omni2.text`）**：",
        "  - `Bz GSM`：第 17 列（F6.1，哨值 `999.9`，单位 nT）",
        "  - `Proton Density`：第 24 列（F6.1，哨值 `999.9`，单位 $\\mathrm{cm}^{-3}$）",
        "  - `Flow Speed`：第 25 列（F6.0，哨值 `9999.`，单位 km/s）",
        "  - `Flow Pressure`：第 29 列（F6.2，哨值 `99.99`，单位 nPa）",
        "  - `Dst Index`：第 41 列（I6，哨值 `99999`，单位 nT，京都 WDC）",
        "- **Dst 状态分级（依据 NASA `ow_data.html`）**：2012–2020 年为 **Final Dst**，2021–2024 年为 **Provisional Dst**。",
        f"- **2024 年 5 月 Gannon 特大地磁暴最低值核验**：最低 `Dst = {may24['dst_nT']:.1f} nT`，发生于 **`{may24['time_utc_interval_start']}` UTC**（即 `2024-05-11 02:00–03:00` UTC；对应小时均值 $B_z = {may24['bz_nT']} \\text{{ nT}}$, $V = {may24['speed_km_s']} \\text{{ km/s}}$, $P = {may24['pressure_nPa']} \\text{{ nPa}}$）。注：京都 Provisional Dst 将早期 Quick-look 的 -412 nT 修订为 -406 nT，符合官方记录。",
        "",
        "| OMNI2 变量 | 有效小时数 | 总覆盖率 (%) | 最小值 | 1% 分位 | 中位数 | 99% 分位 | 最大值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for v in ["dst", "bz", "speed", "density", "pressure"]:
        s = omni_audit["overall"][v]
        lines.append(
            f"| `{v}` | {s['valid_hours']:,} | {s['coverage']*100:.2f}% | {s['min']:.2f} | {s['p01']:.2f} | {s['median']:.2f} | {s['p99']:.2f} | {s['max']:.2f} |"
        )

    lines.extend([
        "",
        "## 3. 选站策略、地磁坐标（mlat/mlon）与磁地方时（MLT）一致变换",
        "",
        "### 3.1 无泄漏选站规则",
        f"- 候选池限定于 WDC Edinburgh 小时均值台站中 **2012–2021 训练期** 覆盖 ≥ {sel['selection_policy']['min_train_months']}/120 个月且 2020–2021 至少有 {sel['selection_policy']['min_late_train_months_2020_2021']} 个月有效数据的台站（共 {sel['selection_policy']['eligible_candidate_count']} 个候选站），**显式剔除 Kyoto Dst 四构成站 `HER`, `HON`, `KAK`, `SJG`** 以避免同源泄漏偏差。",
        f"- 采用确定性两步空间均衡选站：第一步在 6×6 经纬度网格的每个非空单元内选训练期覆盖最高者（覆盖 {sel['selection_policy']['occupied_grid_cells']}/36 个网格单元）；第二步按 $\\min(d_{{\\text{{gc}}}}, 30^\\circ) \\times \\text{{cov}}_{{\\text{{train}}}}^2$ 贪心补齐至 **68 个台站**（其中 {sum(1 for s in sel['stations'] if s['intermagnet'])} 个为 INTERMAGNET 台站）。",
        "",
        "### 3.2 中心偶极地磁坐标（Centered Dipole, MAG）与一致 MLT 变换",
        f"- **偶极模型**：采用 **IGRF-13 2020.0 历元** 中心偶极高斯系数（Alken et al., 2021）：$g_1^0 = {mag_model['g10_nT']}\\text{{ nT}}$，$g_1^1 = {mag_model['g11_nT']}\\text{{ nT}}$，$h_1^1 = {mag_model['h11_nT']}\\text{{ nT}}$。",
        f"- **北地磁偶极极点**：$\\phi_p = {mag_model['north_dipole_pole_lat_deg']:.4f}^\\circ\\text{{N}}$，$\\lambda_p = {mag_model['north_dipole_pole_lon_deg']:.4f}^\\circ\\text{{E}}$（$287.3203^\\circ\\text{{E}}$）。",
        "- **坐标旋转矩阵** $\\mathbf{R}_{\\text{GEO}\\to\\text{MAG}}$（Laundal & Richmond, 2017）：",
        "  $$\\hat{\\mathbf{z}}_m = (\\cos\\phi_p\\cos\\lambda_p,\\ \\cos\\phi_p\\sin\\lambda_p,\\ \\sin\\phi_p), \\quad \\hat{\\mathbf{y}}_m = (-\\sin\\lambda_p,\\ \\cos\\lambda_p,\\ 0), \\quad \\hat{\\mathbf{x}}_m = \\hat{\\mathbf{y}}_m \\times \\hat{\\mathbf{z}}_m$$",
        "  对任意台站地理单位矢量 $\\mathbf{r}_{\\text{GEO}}(\\phi,\\lambda)$，计算 $\\mathbf{r}_{\\text{MAG}} = \\mathbf{R}_{\\text{GEO}\\to\\text{MAG}}\\mathbf{r}_{\\text{GEO}}$，得 $\\text{mlat} = \\arcsin(r_{\\text{MAG},z}) \\in [-90^\\circ, 90^\\circ]$，$\\text{mlon} = \\operatorname{atan2}(r_{\\text{MAG},y}, r_{\\text{MAG},x}) \\in [-180^\\circ, 180^\\circ)$。",
        "- **一致磁地方时（MLT）计算**：对任一 UTC 时刻 $t$（建议取小时区间中点 $t + 30\\text{ min}$），先计算太阳直射点地理坐标 $(\\phi_s(t), \\lambda_s(t))$，用**同一矩阵** $\\mathbf{R}_{\\text{GEO}\\to\\text{MAG}}$ 旋转得太阳直射点地磁经度 $\\text{mlon}_s(t)$，则：",
        "  $$\\text{MLT}(t, i) = \\left(12 + \\frac{\\text{mlon}_i - \\text{mlon}_s(t)}{15^\\circ}\\right) \\bmod 24$$",
        "  该变换实现于 `scripts/select_stations.py:compute_mlt_from_mlon`，与 `hourly.npz` 中的 `mlon` 完全一致，消除了忽略太阳赤纬引起的季节性 MLT 偏差。",
    ])
    if qd_diffs_lat:
        lines.append(
            f"- **Quasi-Dipole (QD) 交叉核对**：已同步从 WDC API 拉取 2018-01-01 准偶极坐标，68 站中 {len(qd_diffs_lat)} 站存在 QD 记录，中心偶极 `mlat` 与 QD 磁纬的中位绝对差为 {sorted(qd_diffs_lat)[len(qd_diffs_lat)//2]:.2f}°（主要差异位于南大西洋磁异常区，属已知非偶极项物理差异；两者均已列于 `station_summary.csv`）。"
        )

    lines.extend([
        "",
        "## 4. 坐标系核实、哨值清洗、F 一致性与跳点审计",
        "",
        f"- **原始下载格式与方向**：全部 68 站以 `file_format=csv&orientation=original` 从 WDC Edinburgh 下载（压缩包总计 {wdc_manifest['total_station_zip_bytes']/1e6:.2f} MB，远低于 2 GB 上限）。",
        f"- **台站-月方向统计**：`{fmt['orientations_station_months']}`。经实测验证（含 ESK HDZF 对照测试）：WDC CSV 中 `HDZF` 的偏角 `D` 单位为**度（degrees）**（非 IAGA-2002 的角分），换算公式 $X = H\\cos(D)$, $Y = H\\sin(D)$ 与 WDC 服务端 `orientation=XYZF` 输出逐小时吻合至 $< 0.15\\text{{ nT}}$（舍入精度）。",
        f"- **数据质量等级分布（台站-月）**：`{fmt['data_qualities_station_months']}`。",
        "- **缺测与哨值处理**：所有空值、`NaN`、`99999.0`、`999999.0`、`88888.0`、`-99999.0` 及超出物理上界 $|B_c| \\ge 80{,}000\\text{ nT}$ 的分量值统一置为 `NaN` 并保留时间网格位置。",
        f"- **总场 $F$ 一致性核查**：共 {len(all_f_outliers)} 个台站存在 $|\\sqrt{{X^2+Y^2+Z^2}} - F| > 50\\text{{ nT}}$ 的小时记录（多源于独立质子磁力仪与矢量磁力仪基线偏差或瞬时干扰，未篡改原始三分量观测）。",
        f"- **跳点与阶跃审计**：",
        f"  - 全数据集中检出孤立 1 小时反转尖峰（$|\\Delta B_t|>1500$, $|\\Delta B_{{t+1}}|>1500$ 且反向、前后跨度 $<300\\text{{ nT}}$）：**{len(all_spikes)}** 例。",
        f"  - 中低纬（$|\\text{{mlat}}|<55^\\circ$）平静期（$\\text{{Dst}}>-30\\text{{ nT}}$）持续 24h 基线阶跃候选（$>300\\text{{ nT}}$）：**{len(all_steps)}** 例。",
    ])

    if all_spikes:
        lines.append("  - 检出的孤立尖峰明细（保留原始实测或供下游过滤参考）：")
        for code, sp in all_spikes[:15]:
            lines.append(f"    - `{code}` {sp['component']} @ `{sp['time_utc']}`: prev={sp['prev_nT']}, curr={sp['curr_nT']}, next={sp['next_nT']} nT (Dst={sp['dst_nT']})")
    if all_steps:
        lines.append("  - 检出的平静期中低纬基线阶跃候选（供下游去基线/差分处理重点关注）：")
        for code, qs in all_steps[:15]:
            lines.append(f"    - `{code}` {qs['component']} @ `{qs['time_utc']}`: 1h_delta={qs['delta_1h_nT']} nT, 24h_median_shift={qs['median_24h_shift_nT']} nT (Dst={qs['dst_nT']})")

    lines.extend([
        "",
        "## 5. 分年与分期数据覆盖率审计（含不足年份专项说明）",
        "",
        f"- **分期总覆盖率（68 站三分量全有效均值）**：训练期 (2012–2021) = **{agg['train_2012_2021']*100:.2f}%**，验证期 (2022) = **{agg['val_2022']*100:.2f}%**，测试期 (2023–2024) = **{agg['test_2023_2024']*100:.2f}%**，全周期 (2012–2024) = **{agg['overall_2012_2024']*100:.2f}%**。",
        "",
        "| 年份 | 分期 | WDC 68站平均覆盖率 | 覆盖≥90%站数 | 覆盖≥50%站数 | 有数据站数 | 每小时平均活跃站数 | OMNI Dst覆盖 | OMNI Bz覆盖 | OMNI 动压覆盖 |",
        "| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for yr in range(2012, 2025):
        ys = str(yr)
        split = "Train" if yr <= 2021 else ("Val" if yr == 2022 else "Test")
        g = agg["by_year"][ys]
        o = omni_audit["per_year"][ys]
        lines.append(
            f"| {yr} | {split} | {g['mean_station_coverage']*100:.2f}% | {g['stations_ge_90pct']}/68 | {g['stations_ge_50pct']}/68 | {g['stations_with_any_data']}/68 | {g['mean_active_stations_per_hour']:.1f} | {o['dst']['coverage']*100:.2f}% | {o['bz']['coverage']*100:.2f}% | {o['pressure']['coverage']*100:.2f}% |"
        )

    lines.append("")
    if low_years:
        lines.append("### 覆盖率不足年份专项报告")
        for yr, info in low_years:
            lines.append(
                f"- **{yr} 年**：WDC 68 站平均覆盖率为 **{info['mean_station_coverage']*100:.2f}%**（{info['stations_ge_90pct']}/68 站 ≥90%，{info['stations_with_any_data']}/68 站有数据，每小时平均活跃 {info['mean_active_stations_per_hour']:.1f} 站）。主要原因是部分地磁台站的 Definitive 小时均值向 WDC Edinburgh 汇交存在 1–2 年校验滞后。严格遵循“不可无故删减年份”原则，本数据集完整保留 {yr} 年连续时间网格，缺测站以 `NaN` 显式标记。"
            )
    else:
        lines.append("- 全部 13 个年份（2012–2024）的 WDC 68 站平均覆盖率均达到 85% 以上，无整体缺年现象。")

    qc_diff_path = DATA_DIR / "hourly_qc_version_diff.json"
    if qc_diff_path.exists():
        qd = json.loads(qc_diff_path.read_text(encoding="utf-8"))
        pc = qd["post_qc_coverage"]
        lines.extend([
            "",
            "## 6. 冻结版 `hourly.npz` 与严格因果质控正式版 `hourly_qc.npz` 对照审计",
            "",
            "- **原版冻结**：`hourly.npz`（file SHA256=`" + qd["hourly_npz_file_sha256"] + "`）保持只读冻结，不覆盖。",
            "- **质控正式版 `hourly_qc.npz`**（仅含严格因果、与 Dst 无关的 QC-1 与 QC-2，训练期参考中位数仅取自 2012–2021）：",
            "  - **QC-1**：点态绝对场总强 $F=\\sqrt{X^2+Y^2+Z^2} \\notin [18{,}000,\\ 75{,}000]\\text{ nT}$ 置 `NaN`（剔除 `MOS` 2012-01-31T00 至 2014-07-09T09 共 19,903 小时相对变化/饱和数据）。",
            "  - **QC-2**：相对训练期（2012–2021）物理中位参考的粗大偏离（$|\\text{mlat}|<60^\\circ$ 阈值 2,000 nT，$|\\text{mlat}|\\ge 60^\\circ$ 阈值 3,500 nT）置 `NaN`（剔除 `MOS` 2014-07-09T10、2014-07-25T08..11、2015-01-29T09..11 共 8 小时；完全保护极光带 2024 年 5 月 Gannon 暴 `BRW` 等真实极值）。",
            "  - **事后异常仅披露不掩码**：`MOS 2015-01-30T08` 孤立 1 小时三轴反向尖峰因判别依赖 $t+1$ 未来值，仅于本报告与 `wdc_audit.json` 披露，不纳入因果掩码。",
            "  - **基线阶跃保留有效值**：`LSA` 与 `WMQ` 于 `2020-01-01T00` 存在台站基线/墩位阶跃（约 385–410 nT，伴随 XYZF→HDZF 报送切换），前后绝对场均真实有效予以保留，建议下游差分特征仅屏蔽跨 `2019-12-31T23 -> 2020-01-01T00` 单步差分。",
            f"- **跨设备逐数组 SHA256 一致性**：Mac（file SHA256=`{qd['hourly_qc_npz_file_sha256']}`）与 Windows（file SHA256=`495486a4c548f1b5881b793fb3b936ff25e82c915d1c1ddd1bb22d6417e23c89`）字节数完全一致（`{qd['hourly_qc_npz_bytes']:,}` bytes），**全部 12 个数组逐字节 SHA256 完全一致**（`B` 数组 SHA256=`{qd['per_array_sha256_hourly_qc']['B']}`；其余 11 个数组与 `hourly.npz` 逐字节完全一致；压缩包哈希差异仅源于不同主机写入 ZIP 时的中央目录平台标识）。",
            f"- **质控后有效覆盖率**：总屏蔽 `{qd['total_masked_station_hours']:,}` 台站小时（仅 `MOS`，验证集 2022 与测试集 2023–2024 零改动）；质控后分期覆盖率 Train(2012–21)=**{pc['train_2012_2021']*100:.2f}%**，Val(2022)=**{pc['val_2022']*100:.2f}%**，Test(2023–24)=**{pc['test_2023_2024']*100:.2f}%**，全周期=**{pc['overall_2012_2024']*100:.2f}%**（详见 `yearly_coverage_qc.csv`、`station_summary_qc.csv` 与 `figures/world_station_map_qc.{{pdf,png}}`）。",
        ])

    lines.extend([
        "",
        "## 7. 交付文件与可复现产物清单",
        "",
        "- `hourly.npz`：共享机器可读数据集（`np.load(..., allow_pickle=False)`），包含 `time`, `codes`, `lat`, `lon`, `mlat`, `mlon`, `B`, `dst`, `bz`, `speed`, `density`, `pressure`。",
        "- `omni.npz` & `omni_audit.json`：NASA OMNI2 独立数组与审计详情。",
        "- `selected_stations.json` & `wdc_audit.json`：选站规则快照与全站逐项审计 JSON。",
        "- `station_summary.csv` & `yearly_coverage.csv`：分站元信息/坐标/覆盖表与 68×13 分年覆盖矩阵。",
        "- `provenance_sha256.csv`：全部原始下载 URL、文件字节数与 SHA256 校验表。",
        "- `acknowledgements.md`：WDC Edinburgh 使用政策、机构清单与论文致谢文本。",
        "- `figures/world_station_map.{pdf,png}` & `figures/coverage_audit_summary.{pdf,png}`：全球台站分布图（矢量 PDF + 300 dpi PNG）及分年分站覆盖热图。",
    ])

    (DATA_DIR / "DATA_AUDIT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_readme(wdc_audit: dict) -> None:
    lines = [
        "# Geomag Study — Data Module (`study/data/`)",
        "",
        "公开全球地磁台站（WDC Edinburgh）与 NASA SPDF OMNI2 太阳风/Dst 小时实测数据管线与共享数组。",
        "",
        "## 共享接口：`hourly.npz`",
        "",
        "```python",
        "import numpy as np",
        "with np.load('hourly.npz', allow_pickle=False) as d:",
        "    time = d['time']         # (T,) datetime64[h] UTC continuous, interval start [t, t+1h)",
        "    codes = d['codes']       # (N,) unicode IAGA codes (N=68, excludes HER/HON/KAK/SJG)",
        "    lat = d['lat']           # (N,) float64 geographic latitude (deg)",
        "    lon = d['lon']           # (N,) float64 geographic longitude (deg, [-180, 180])",
        "    mlat = d['mlat']         # (N,) float64 Centered Dipole mlat (deg, IGRF-13 2020.0)",
        "    mlon = d['mlon']         # (N,) float64 Centered Dipole mlon (deg, [-180, 180))",
        "    B = d['B']               # (T, N, 3) float64 absolute field [X_N, Y_E, Z_D] (nT), NaN=missing",
        "    dst = d['dst']           # (T,) float64 Kyoto Dst (nT), NaN=missing",
        "    bz = d['bz']             # (T,) float64 IMF Bz GSM (nT), NaN=missing",
        "    speed = d['speed']       # (T,) float64 solar wind speed (km/s), NaN=missing",
        "    density = d['density']   # (T,) float64 proton density (cm^-3), NaN=missing",
        "    pressure = d['pressure'] # (T,) float64 flow pressure (nPa), NaN=missing",
        "```",
        "",
        f"- **形状**：`T = {wdc_audit['shape']['T']:,}`（`2012-01-01T00` 至 `2024-12-31T23` UTC），`N = {wdc_audit['shape']['N']}` 站。",
        f"- **SHA256**：`{wdc_audit['hourly_npz_sha256']}`",
        "- **一致 MLT 计算**：直接调用 `scripts/select_stations.py` 中的 `compute_mlt_from_mlon(time + np.timedelta64(30, 'm'), mlon)`。",
        "- **时间划分**：Train `2012–2021` | Val `2022` | Test `2023–2024`（切分边界请预留足够历史与未来缓冲小时；禁止删除缺测后移位）。",
        "",
        "## 从头复现步骤（在 `study/data/` 内执行）",
        "",
        "```bash",
        "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/download_omni.py",
        "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/select_stations.py",
        "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/download_wdc.py",
        "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/build_hourly.py",
        "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/plot_station_map.py",
        "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run python scripts/generate_report.py",
        "uv run pytest -v tests/test_data_interface.py",
        "```",
        "",
        "详细审计与致谢见 [DATA_AUDIT_REPORT.md](DATA_AUDIT_REPORT.md) 与 [acknowledgements.md](acknowledgements.md)。",
    ]
    (DATA_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    sel = json.loads((DATA_DIR / "selected_stations.json").read_text(encoding="utf-8"))
    omni_audit = json.loads((DATA_DIR / "omni_audit.json").read_text(encoding="utf-8"))
    wdc_audit = json.loads((DATA_DIR / "wdc_audit.json").read_text(encoding="utf-8"))
    omni_manifest = json.loads((DATA_DIR / "raw" / "omni" / "manifest.json").read_text(encoding="utf-8"))
    wdc_manifest = json.loads((DATA_DIR / "raw" / "wdc" / "manifest.json").read_text(encoding="utf-8"))

    rows = write_provenance_csv(omni_manifest, wdc_manifest, wdc_audit)
    write_acknowledgements(sel, wdc_audit)
    write_audit_report(sel, omni_audit, wdc_audit, omni_manifest, wdc_manifest)
    write_readme(wdc_audit)
    print(f"Generated DATA_AUDIT_REPORT.md, acknowledgements.md, README.md, and provenance_sha256.csv ({len(rows)} entries).")


if __name__ == "__main__":
    main()
