# 世界地图底图来源与版权许可说明

- **文件名**：`ne_110m_land.geojson`（位于 `evidence/data/ne_110m_land.geojson` 及 `study/data/raw/ne_110m_land.geojson`）
- **数据来源**：Natural Earth 1:110m Physical Vectors — Land Polygons（`ne_110m_land`）
- **官方下载 URL**：<https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson>（项目主页：<https://www.naturalearthdata.com/>）
- **SHA-256**：`9e0729ee253ca7d7a5c4ae9395fb1902264c5377c52e224d13dd85010e2835d9`（138,160 bytes）
- **版权与使用许可**：**Public Domain（公有领域，CC0 等效）**。Natural Earth 所有矢量与栅格地理底图均置于公有领域，可自由用于科研绘图、中文重绘、出版与二次分发，无需额外授权（官方条款见 <https://www.naturalearthdata.com/about/terms-of-use/>）。
- **坐标系与字段**：WGS84 地理经纬度（`CRS84`，lon ∈ `[-180, 180]`，lat ∈ `[-90, 90]`），GeoJSON `Polygon` / `MultiPolygon` 陆地轮廓，可直接用 Python `json` + `matplotlib.patches.Polygon` 绘图，无需 Cartopy/PROJ 外部 C 库。
- **复现下载命令**：
  ```bash
  curl --compressed -sSL "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson" -o raw/ne_110m_land.geojson
  ```
