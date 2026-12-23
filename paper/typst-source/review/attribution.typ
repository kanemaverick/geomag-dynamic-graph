#import "design.typ": *
#titleline("S10",[台站与供数机构])
#block[
#set par(first-line-indent:0pt,leading:0.55em)
#set text(size:10.35pt)
感谢爱丁堡世界地磁资料中心、INTERMAGNET 及以下台站与运营单位。小时和分钟样本共涉及 78 个不同的 WDC 台站。下表依 WDC 元数据、历史致谢与站方资料整理，保留供数时期的机构称谓。]
#let a=(
("ABG","Indian Institute of Geomagnetism"),
("ABK LYC UPS","Geological Survey of Sweden"),
("AIA","National Antarctic Scientific Center of Ukraine"),
("ASC ESK KEP LER PST SBL","British Geological Survey"),
("ASP CKI CNB CSY CTA GNG KDU LRM MAW MCQ","Geoscience Australia"),
("BDV","Geophysical Institute, Czech Academy of Sciences"),
("BJN","University of Tromsø, The Auroral Observatory"),
("BMT","Chinese Academy of Sciences, Institute of Geophysics, Beijing"),
("BOU BRW BSL CMO FRD FRN GUA SHU SIT TUC","United States Geological Survey"),
("CBB FCC IQA MEA OTT RES VIC YKC","Geological Survey of Canada"),
("CBI KNY MMB","Japan Meteorological Agency, including Kakioka Magnetic Observatory"),
("CLF KOU PPT","Institut de Physique du Globe de Paris (IPGP)"),
("EYR SBA","Institute of Geological and Nuclear Sciences Limited, New Zealand"),
("FUQ","Instituto Geográfico Agustín Codazzi, Colombia"),
("GAN","ETH Zürich, Institut für Geophysik"),
("GDH THL","DTU Space, National Space Institute, Technical University of Denmark"),
("GUI","Instituto Geográfico Nacional, Spain"),
("HBK TSU","South African National Space Agency"),
("HRN","Institute of Geophysics, Polish Academy of Sciences"),
("HUA","Instituto Geofísico del Perú"),
("IRT","Institute of Solar-Terrestrial Physics, Irkutsk"),
("IZN","Earthquake Research Institute, Türkiye"),
("KIR","Swedish Institute of Space Physics, Kiruna"),
("KNZ","Geospatial Information Authority of Japan"),
("LRV","Science Institute, University of Iceland"),
("LSA","State Seismological Bureau, Beijing"),
("MOS","Moscow Magnetic Observatory, IZMIRAN"),
("NGK SHE","GFZ Helmholtz Centre for Geosciences"),
("NUR","Finnish Meteorological Institute"),
("NVS","Trofimuk Institute of Petroleum Geology and Geophysics, Siberian Branch of RAS"),
("PET","Institute of Cosmophysical Research and Radio Wave Propagation, RAS"),
("PIL","Servicio Meteorológico Nacional, Argentina"),
("SFS","Real Instituto y Observatorio de la Armada, Spain"),
("TAM","Centre de Recherche en Astronomie, Astrophysique et Géophysique, and IPGP"),
("TDC","DTU Space and GFZ Helmholtz Centre for Geosciences"),
("VNA","Alfred Wegener Institute and GFZ Helmholtz Centre for Geosciences"),
("VSS","Observatório Nacional, Brazil, and GFZ Helmholtz Centre for Geosciences"),
("WMQ","China Earthquake Administration"))
#let hlist=csv("plots/stations.csv").slice(1).map(z=>z.first())
#let mlist=csv("plots/minute_stations.csv").slice(1).map(z=>z.first())
#let allcodes=a.map(z=>z.first().split(" ")).flatten()
#assert(allcodes.sorted()==(hlist+mlist).dedup().sorted())
#block[
#show table: set text(size:9.65pt)
#table(columns:(52mm,1fr),inset:(x:3.2pt,y:3.45pt),align:(left+horizon,left+horizon),fill:(c,r)=>if calc.rem(r,2)==0 and r>0 {rgb("#f3f6f7")},
linehead, th[台站代码],th[供数台站或机构],linemid,
..a.map(r=>(label(r.at(0),size:8.45pt,fill:ink),text(r.at(1)))).flatten(),lineend)
]
#note[两套选站名单、坐标、逐年覆盖率及原始归属字段见数据包。MOS 的机构字段为空，另据 #link("https://www.izmiran.ru/magnetism/magobs/magobs.shtml?LANG=ru")[IZMIRAN 莫斯科地磁台资料] 补注。]
