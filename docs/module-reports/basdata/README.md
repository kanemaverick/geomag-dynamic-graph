# BAS v2.0 与 OMNI2 复现

在单独的数据工作区下放置 basdata 脚本目录。使用 Python 3.13.7、NumPy 2.3.3、netCDF4 1.7.2 与 curl，预留 20 GB，单连接、CPU、逐月处理。不要在空间不足的电脑解压。依次执行下列命令。

```sh
python -m unittest discover -s basdata -v
python basdata/sources.py all
python basdata/build.py bas
python basdata/build.py join
python basdata/verify.py
python basdata/five.py
python basdata/overlap.py
python basdata/stations.py
```

原档在 raw，数据包在 processed，摘要在 audit。最后一步仅独立查询历史地理元数据，不影响 NPZ。sources.py 遇中断可以续传 BAS，现有完整文件会重验。公开源可能修订，复现时请先与核验报告的下载指纹比对。run.log 保存成功阶段输出，test.log 保存合成测试记录。
