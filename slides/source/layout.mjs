import {createTalk,body,plate,tab,ink,jade,rust,ocean,muted,title,subtitle} from './common.mjs';
import {pages} from './content.mjs';
import fs from 'node:fs/promises';
import path from 'node:path';
const revision=process.argv[2]; if(!/^[a-z0-9_-]+$/.test(revision??''))throw Error('Specify a new revision');
await fs.mkdir('build',{recursive:true});
const talk=createTalk([3,5,6,12,13],pages.length);
const newSlide=n=>talk.makeSlide(pages[n-1]);
const statement=(s,text,y,h=52,pt=19,color=ink,bold=false)=>body(s,'正文',text,60,y,1160,h,pt,color,bold);
const heading=(s,text,x,y,w=380,pt=21)=>body(s,'Panel heading',text,x,y,w,49,pt,ink,true);
const note=(s,text,x,y,w,h,pt=18,col=ink)=>body(s,'解读',text,x,y,w,h,pt,col);
{
 const s=newSlide(1);
 // Uncut map pair and shared legend. The complementary c panel appears on slide 8.
 await plate(s,'briefcase','2024 年 5 月 10 日 18 时与 11 日 03 时的全球台站网络',60,203,1160,415,[0,0,1883,660]);
}
{
 const s=newSlide(2);
 await plate(s,'storm','五月磁暴中行星际磁场南北分量、动压与 Dst 的逐时观测',60,166,764,390);
 heading(s,'5 月 10 日 18 时',861,187,350);
 note(s,'Dst 为 +66 nT，43 个台站中\n有 417 对强正相关。\n连边密度为 46.2%。',861,246,357,105,17.5);
 heading(s,'5 月 11 日 03 时',861,379,350);
 note(s,'Dst 降至 −406 nT，\n连边密度却降到 24.1%。',861,445,358,71,17.5);
 statement(s,'取水平场强度的 12 个小时差分，两站至少有 10 个共同有效值且相关系数 r ≥ 0.7 时连边。',553,44,17.5);
 statement(s,'去掉 10 日 18 时的最后一个差分，强正相关的站对就从 417 对减至 111 对。',603,44,18.5,ink,true);
}
{
 const s=newSlide(3);
 // Both plots keep all station marks and coordinate ticks. Axis notes and legend keys
 // are native PowerPoint text. The empirical coverage thresholds differ by station network.
 await plate(s,'map','全球台站的地理经纬度与测试期覆盖率，虚线为磁赤道',50,166,471,251,[0,85,1380,720]);
 await plate(s,'basmap','极区贡献站的准偶极磁纬、磁地方时相对世界时的偏移与测试期覆盖率',730,157,273,263,[0,80,856,780]);
 const legend=(x,w,label,rows)=>{
    heading(s,label,x,165,w,18.5);
    for(const [i,[key,tint,meaning]] of rows.entries()){
       const y=223+49*i;
       const text=body(s,label+'图例 '+(i+1),key+' '+meaning,x,y,w,42,17,ink);
       text.text.get(key).color=tint;
       text.text.get(key).bold=true;
    }
 };
 legend(537,187,'全球 WDC',[
   ['●','#006C6D','p ≥ 90%'],['■','#AC4929','0 < p < 90%'],['○','#485F6B','无数据']
 ]);
 body(s,'全球站网参考线','虚线为磁赤道',537,370,185,42,17,'#467797');
 legend(1016,212,'极区 SuperMAG',[
   ['●','#164D74','p ≥ 90%'],['○','#006C6D','50% ≤ p < 90%'],
   ['■','#C57348','0 < p < 50%'],['×','#828D93','无观测']
 ]);
 statement(s,'左图按地理经纬度定位。右图径向为准偶极磁纬，角向为训练期磁地方时与世界时的平均时差。',439,49,17,muted);
 tab(s,[['站网','训练期','验证年','测试期','测试起点数'],['全球 WDC','2012–2021','2022','2023–2024','17,482'],['极区 SuperMAG','1997–2004','2005','2006–2008','26,242']],60,510,[260,220,186,250,244],[45,48,48],{header:16.5,size:17.5});
}
{
 const s=newSlide(4);
 await plate(s,'network','全部站对和按磁纬分组的密度变化差，圆点对应平静对照，方块对应风险对照',60,198,606,343,[945,651,938,521]);
 heading(s,'与平静时段相比',715,193,496);
 note(s,'密度多增加 5.31 个百分点。\n95% 区间为 +2.88 至 +7.99。',715,251,505,83,19).text.get('5.31 个百分点').color=ocean;
 heading(s,'与已有类似扰动的时段相比',715,377,505);
 note(s,'增幅差缩至 1.78 个百分点。\n95% 区间为 −0.98 至 +4.55，跨过零。',715,435,505,82,19).text.get('1.78 个百分点').color=rust;
 statement(s,'以越线小时末为零点，比较 −3 至 −1 小时与 −24 至 −15 小时的密度，再扣除对照的同期变化。',570,63,17.5);
}
{
 const s=newSlide(5);
 await plate(s,'architecture','站点与全局两路 GRU 编码、两层消息传递、读出和多时效回归',60,146,1160,280);
 statement(s,'台站输入含过去 12 小时的磁场三分量、磁纬和磁地方时。全局输入含当前和历史 Dst 及太阳风观测。',439,50,17);
 tab(s,[['实测动态图','单位图','地理图','置换图'],['按近期相关性连边','各站只接收自身信息','按站间距离固定边权','保留边权，打乱站点对应']],60,514,[266,282,286,326],[56,62],{header:18.5,size:17,align:['center','center','center','center']});
}
{
 const s=newSlide(6);
 tab(s,[['模型','1 小时','2 小时','3 小时','平均'],['持续性','5.198','8.409','10.666','8.091'],['全站无图 GRU','3.989','6.787','8.966','6.581'],['单位图','4.034','6.835','9.046','6.638'],['地理图','3.990','6.774','8.982','6.582'],['置换图','4.011','6.803','9.022','6.612'],['实测动态图','4.003','6.807','9.026','6.612']],60,184,[202,123,123,123,117],[54,62,62,62,62,62,62],{highlight:6,size:17.5});
 heading(s,'与单位图相比',795,193,422);
 note(s,'动态图的平均误差低 0.026 nT。\n差值的 95% 区间跨过零，\n为 −0.060 至 +0.004 nT。',795,253,425,118,18);
 heading(s,'与置换图相比',795,417,422);
 note(s,'两者的平均误差都约为 6.612 nT。\n不做四舍五入，动态图的误差\n仅低 0.00016 nT。',795,478,425,116,17.5);
}
{
 const s=newSlide(7);
 await plate(s,'leadfig','相邻触发不超过 24 小时即合并。每列为一次越线，颜色表示相对越线小时起点的提前量',60,166,1160,364);
 statement(s,'相邻触发间隔不超过 24 小时就合并。动态图共发出 46 次警报，其中 13 次为虚警。',547,45,18.5);
 statement(s,'动态图有 23 场在越线小时开始时才发报。单位图命中 32 场，同样只有 10 场提前。',601,46,18.5,ink,true);
}
{
 const s=newSlide(8);
 await plate(s,'briefcase','实测 Dst 和逐小时发布的三小时预报，标记 a 和 b 为封面两个时刻',60,152,1160,430,[0,685,1883,717]);
 statement(s,'11 日 03 时实测为 −406 nT。00 时发出的预报为 −272.2 nT，比实测高 133.8 nT。',590,56,19,ink,true);
}
{
 const s=newSlide(9);
 await plate(s,'polarfig','极区两种目标的平均 RMSE 配对差及 95% 区间，两幅子图采用不同的横轴刻度',78,151,1124,427);
 statement(s,'动态图的 AE 误差比静态磁坐标图高 0.149 nT，差值的 95% 区间跨零。',589,53,19,ink,true);
}
{
 const s=newSlide(10);
 await plate(s,'statefig','AE 首次越线前 534 个起点与全测试期的误差差值方向相反',60,163,1160,344);
 statement(s,'按 3 小时冷却规则，181 场中动态图命中 41 场，单位图命中 50 场。两者各有 6 场提前。',531,49,18.5,ink,true);
 statement(s,'分组用到了未来 3 小时的实测值，只能用于事后分析，不能用于发报决策。',593,45,18.5);
}
{
 const s=newSlide(11);
 await plate(s,'replayfig','2005 年的亚暴扩展查准率与查全率曲线，横轴为对数尺度，虚线为阳性率',61,163,450,470,[943,0,940,1112]);
 heading(s,'按亚暴扩展起点对齐',566,192,650);
 note(s,'比较扩展前的连边密度变化，用夜侧减日侧。\n1997–2004 年的 4,017 对相差 −0.633 个百分点，\n2006–2008 年的 1,224 对相差 −0.798 个百分点。',566,248,650,118,18.5);
 heading(s,'每 5 分钟预报随后 15 分钟的扩展',566,416,650);
 note(s,'2005 年全年回放的平均查准率为 2.218%，\n接近阳性率 2.137%。两者之差的 95% 区间跨零。',566,482,651,80,18.5);
}
{
 const s=newSlide(12);
 // All counts use the same forecast-only transition trigger from Supplement S9.8a.
 // The intervals in S9.8b use seven-day calendar blocks, unlike the 48 h blocks on page 6.
 tab(s,[
   ['Dst 可用情况','平均 RMSE','动态图减单位图','差值的 95% 区间','发报','命中','虚警','早报'],
   ['有最新 Dst','6.612','−0.026','−0.059 至 +0.005','101','32','69','9'],
   ['晚到 1 小时','7.424','−0.025','−0.057 至 +0.009','95','25','70','6'],
   ['无历史 Dst','12.288','−0.582','−0.985 至 −0.144','92','33','59','17']
 ],60,166,[192,158,191,252,91,91,91,94],[55,58,58,58],{header:17,size:18,highlight:3});
 statement(s,'无历史 Dst 时，动态图的集成误差比单位图低 0.582 nT，但三个随机种子中有一个结果相反。',414,50,18,ink,true);
 statement(s,'与置换图相比，误差差值的 95% 区间为 −0.228 至 +0.007 nT，跨过零。',467,48,18);
 statement(s,'未来 3 小时内任一 Dst 预测值 ≤ −50 nT 即为阳性。仅在由阴转阳且前两小时未发报时报警。',535,48,17.5);
 statement(s,'第 7 页按 24 小时合并警报，两页的次数不能直接比较。',591,48,18,jade);
}
{
 const s=newSlide(13);
 tab(s,[['预报目标','计分规则','越线场次','动态图早报','单位图早报'],['全球 Dst ≤ −50 nT','间隔 ≤ 24 小时合并','50','10','10'],['极区 AE ≥ 500 nT','3 小时冷却','181','6','6']],60,202,[270,285,155,225,225],[58,72,72],{header:18,size:18.5,align:['left','left','right','right','right']});
 statement(s,'台站同步可以反映共同驱动。和已有扰动的时段相比，越线前增密的证据减弱。',466,62,20,ink,true);
 statement(s,'历史回放假设资料按时到达。极区年基线可能用到后续观测，实际提前量还需验证。',548,58,19,jade);
}
const clock=t=>String(Math.floor(t/60)).padStart(2,'0')+'′'+String(t%60).padStart(2,'0')+'″';
let cursor=0;
const sections=pages.map((p,i)=>{
 const start=cursor; cursor+=p.time;
 return '## '+String(i+1).padStart(2,'0')+'　'+(i?p.title:'五月磁暴的两张站网快照')+'\n\n'+clock(start)+' 至 '+clock(cursor)+'　约 '+p.time+' 秒\n\n'+p.cues.join('\n\n')+'\n\n> '+p.sources[0].split('。')[0]+'。';
});
const script='# '+title+'\n\n'+subtitle+'\n\n全程约 '+Math.floor(cursor/60)+' 分 '+cursor%60+' 秒，含看图停顿。小时资料均以 UTC 小时末为准。每页末尾的引用供核对，不必朗读。\n\n'+sections.join('\n\n')+'\n\n## 数据来源与使用范围\n\n感谢 WDC Edinburgh、INTERMAGNET 及各台站提供观测，感谢京都 WDC 及供数机构提供 Dst 和 AE，感谢 NASA GSFC/SPDF 及相关卫星任务提供 OMNI2。底图取自 Natural Earth。全球资料按假设到达时间回放，实际可能存在延迟或修订。\n\n感谢 SuperMAG 和协作台网提供高纬观测。极区采用 Shore、Freeman 与 Gjerloev 通过 BAS 极地数据中心发布的第二版分箱档，使用空间重建前的贡献站记录，年度基线可能用到后续观测。Contains public sector information licensed under the Open Government Licence v3.0.\n\n亚暴目录取自 Forsyth、Lazzeri 和 Samsonov 的 SOPHIE EPT 80，目录衍生统计沿用 CC BY-NC-SA 4.0。资料仅供本地课程研究。完整供数机构和致谢见配套补充材料 S10–11。\n';
await fs.writeFile(path.join('build',revision+'.md'),script);
await fs.writeFile(path.join('build',revision+'.json'),JSON.stringify(pages,null,2));
await talk.save(revision);
