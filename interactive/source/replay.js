'use strict';
(() => {
const $ = id => document.getElementById(id);
const all = sel => Array.from(document.querySelectorAll(sel));
const {frames, sites, models, land} = JSON.parse($('data').textContent);
const values = frames.map(f => f.dst);
const end = frames.length-1;
const low = a => a.indexOf(Math.min(...a));
const actualMin = low(values);
const clamp = (v,a,b) => Math.max(a,Math.min(b,v));
const fmt = (v,digits=0) => {
  const s = Math.abs(v).toFixed(digits);
  return (Number(s) === 0 ? '' : v < 0 ? '−' : '+') + s;
};
const two = n => String(n).padStart(2,'0');
const calendar = k => new Date(Date.UTC(2024,4,9,1+k));
const when = k => calendar(k).getUTCDate()+' 日 '+two(calendar(k).getUTCHours())+':00';
const labelTime = k => when(k).replace(':00',' 时');
const iso = k => calendar(k).toISOString().replace(':00.000Z','Z');
const project = s => [(180+s.lon)*3,(90-s.lat)*3];
const xy = sites.map(project);
const ns = 'http://www.w3.org/2000/svg';
function svg(parent,name,attrs,text) {
  const el = document.createElementNS(ns,name);
  for (const [key,val] of Object.entries(attrs)) el.setAttribute(key,val);
  if (text !== undefined) el.textContent = text;
  parent.appendChild(el);
  return el;
}
let index = 41, h = 3, model = 'gnn_dynamic_obs', station = -1, playing = null;
let forecast, forecastMin, degrees, currentFrame;
const graphs = [];
const chosen = () => model === 'gnn_dynamic_obs' ? '实测动态图' : models[model].label;
for (const [id,obj] of Object.entries(models)) $('model').add(new Option(obj.label,id));
$('station').add(new Option('全部台站','-1'));
sites.forEach((s,k) => $('station').add(new Option(s.code,String(k))));
$('land').setAttribute('d',land);

function makeGrid() {
  const g = $('grid');
  g.replaceChildren();
  const w = $('map').getBoundingClientRect().width;
  const label = (x,y,t,anchor) => {
    const text = svg(g,'text',{x,y,'text-anchor':anchor},t);
    text.style.fontSize = (Math.max(14, 11880/w))+'px';
  };
  for(let lon = -120; lon < 180; lon+=60) {
    const x = 540+lon*3;
    svg(g,'path',{d:'M'+x+' 0V540'});
    if(w>520) label(x,24,Math.abs(lon)+'°'+(lon===0?'':lon<0?'W':'E'),'middle');
  }
  for(let lat = -60; lat<=60; lat+=30) {
    const y = 270-lat*3;
    svg(g,'path',{d:'M0 '+y+'H1080','stroke-dasharray':lat===0?'none':'4 5'});
    if(w>520 && lat%60===0) label(8,y-7,Math.abs(lat)+'°'+(lat===0?'':lat<0?'S':'N'),'start');
  }
}

// Longitude follows the shorter signed offset. A wrapped edge has exactly two segments.
function pathFor(a,b) {
  const [x1,y1] = xy[a], [x2,y2] = xy[b];
  const line = (x,y,u,v) => 'M'+x+' '+y+'L'+u+' '+v;
  const dx = x2-x1;
  if(Math.abs(dx)<=540) return line(x1,y1,x2,y2);
  const border = dx>0 ? 0 : 1080;
  const y = y1 + (y2-y1)*(border-x1)/(dx>0 ? dx-1080 : dx+1080);
  return line(x1,y1,border,y)+line(1080-border,y,x2,y2);
}

function drawMap() {
  currentFrame = frames[index];
  const {active, edges, pairs} = currentFrame;
  degrees = sites.map(() => 0);
  $('active').textContent = active.length;
  $('edges').textContent = edges.length;
  $('pairs').textContent = pairs;
  $('density').textContent = (100*edges.length/pairs).toFixed(1)+'%';
  $('map').setAttribute('aria-label',when(index)+' UTC，有效台站 '+active.length+' 个，正边 '+edges.length+' 条');
  $('links').replaceChildren();
  $('dots').replaceChildren();
  const lf = document.createDocumentFragment(), df = document.createDocumentFragment();
  for (const [a,b] of edges) {
    degrees[a]++; degrees[b]++;
    svg(lf,'path',{d:pathFor(a,b),'data-a':a,'data-b':b});
  }
  $('links').appendChild(lf);
  const sw = $('map').getBoundingClientRect().width;
  const scale = clamp(760/sw,1,1.65);
  for (const id of active) {
    const [x,y] = xy[id];
    const group = svg(df,'g',{transform:'translate('+x+' '+y+')','data-id':id,
      'data-code':sites[id].code,'data-degree':degrees[id],role:'button','aria-label':sites[id].code+'，度 '+degrees[id]});
    const radius = Math.sqrt(12+degrees[id]*1.7)*scale;
    svg(group,'circle',{r:Math.max(radius+3,11*scale),fill:'transparent'});
    svg(group,'circle',{class:'point',r:radius});
    group.addEventListener('pointerenter',e => {
      if(e.pointerType==='mouse' && station<0 && !playing) highlight(id);
    });
    group.addEventListener('pointerleave',e => {
      if(e.pointerType==='mouse' && station<0 && !playing) highlight(-1);
    });
    group.addEventListener('click',() => {
      stop(); pick(station===id ? -1 : id);
    });
  }
  $('dots').appendChild(df);
  for(let i=0; i<sites.length; i++) {
    const valid = active.includes(i);
    const o = $('station').options[i+1];
    o.textContent = sites[i].code + (valid ? '' : ' · 缺测');
    o.disabled = !valid;
  }
  highlight(station);
}

function highlight(id) {
  const valid = currentFrame.active.includes(id);
  const wide = $('map').getBoundingClientRect().width;
  const mobile = wide < 520;
  const adjacent = new Set();
  for (const path of $('links').children) {
    const a = +path.dataset.a, b = +path.dataset.b;
    const linked = valid && (a===id || b===id);
    if(linked) adjacent.add(a===id ? b : a);
    path.classList.toggle('linked',linked);
    path.style.strokeOpacity = !valid ? (mobile ? .15 : .24) : linked ? .86 : .041;
    path.style.strokeWidth = linked ? (mobile ? 1 : 1.6) : (mobile ? .65 : .95);
  }
  for (const el of $('dots').children) {
    const ix = +el.dataset.id;
    el.classList.toggle('focus',ix===id);
    el.classList.toggle('faint',valid && ix!==id && !adjacent.has(ix));
    el.setAttribute('aria-pressed',String(ix===station));
  }
  const annotation = $('annotation');
  annotation.replaceChildren();
  const labelled = valid ? id : (index===41 && id===-1 ? sites.findIndex(s=>s.code==='LRV') : -1);
  if(labelled>=0) {
    const [x,y] = xy[labelled], dx = x>830 ? -1 : 1, dy = y<64 ? 1 : -1;
    const s = clamp(760/wide,1,1.9);
    const xx = x+dx*28*s, yy = clamp(y+dy*32*s,28,505);
    svg(annotation,'path',{d:'M'+(x+dx*8*s)+' '+(y+dy*8*s)+'L'+xx+' '+yy+'h'+(dx*10*s)});
    svg(annotation,'text',{x:xx+dx*14*s,y:yy+6*s,'text-anchor':dx>0?'start':'end',
          'font-size':18*s,'stroke-width':4*s},sites[labelled].code);
  }
  if(id < 0) $('stationInfo').textContent = mobile ? '点台站查看邻边 · r ≥ 0.70' : '点击台站查看邻边与度';
  else if(!valid) $('stationInfo').textContent = '该站当前窗口无效，显示全网';
  else {
    const loc = sites[id];
    const coords = Math.abs(loc.lat).toFixed(1)+'°'+(loc.lat>=0?'N':'S')+' '+Math.abs(loc.lon).toFixed(1)+'°'+(loc.lon>=0?'E':'W');
    $('stationInfo').textContent = (station < 0 ? loc.code+' · ' : '')+'度 '+degrees[id]+' · '+coords;
  }
  $('clear').hidden = station<0;
}
function pick(id) {
  station = id;
  $('station').value = String(id);
  highlight(id);
}
$('station').addEventListener('change',e=>pick(+e.target.value));
$('clear').onclick = () => { pick(-1); $('station').focus(); };

function marker(parent,x,y,isObs,r) {
  if(isObs) svg(parent,'circle',{class:'pinObs',cx:x,cy:y,r});
  else svg(parent,'path',{class:'pinPred',d:'M'+x+' '+(y-r)+'l'+r+' '+r+' -'+r+' '+r+' -'+r+' -'+r+'Z'});
}
function makeChart(box,detail) {
  const g=box.querySelector('svg'), w=box.clientWidth, ht=box.clientHeight;
  if(!w || !ht) return;
  const thin=w<520;
  const x0=thin?34:44, x1=w-(thin?10:16), y0=10, y1=ht-(detail ? 28:36);
  const a=detail ? 32 : 0, b=detail ? 61:end;
  const x=i=>x0+(i-a)*(x1-x0)/(b-a), y=v=>y0+(100-v)*(y1-y0)/570;
  g.setAttribute('viewBox','0 0 '+w+' '+ht);
  g.replaceChildren();
  const text=(xx,yy,s,anchor='middle')=>svg(g,'text',{x:xx,y:yy,'text-anchor':anchor},s);
  const line=(x1,y1,x2,y2,cls)=>svg(g,'line',{x1,y1,x2,y2,class:cls});
  if(detail && forecastMin!==actualMin) {
    svg(g,'rect',{x:Math.min(x(actualMin),x(forecastMin)),y:y0,width:Math.abs(x(forecastMin)-x(actualMin)),
      height:y1-y0,fill:'#f8ebe5'});
  }
  for (const v of (detail || ht<162 ? [0,-200,-400] : [100,0,-100,-200,-300,-400])) {
    line(x0,y(v),x1,y(v),v===0?'axis zero':'axis');
    text(x0-8,y(v)+4,fmt(v),'end');
  }
  if(detail) {
    for(const k of [35,41,47,53,59]) {
      line(x(k),y0,x(k),y1,'vgrid');
      const hour = two(calendar(k).getUTCHours());
      text(x(k),ht-7,k===35?'10 日 12':k===47?'11 日 00':hour);
    }
  } else {
    for(const k of [0,23,47,71,95,119,143]) {
      line(x(k),y0,x(k),y1,'vgrid');
      const day=calendar(k).getUTCDate();
      const tick = w<850 ? (k===0 && w>480 ? '9 日 01 时' : day+'日') :
        (k===0?'5 月 9 日 01 时':day+' 日 00 时');
      text(x(k),ht-5,tick,k===0?'start':k===143?'end':'middle');
    }
    const range=$('timeline');
    range.style.left=(x0-8)+'px'; range.style.width=(x1-x0+16)+'px'; range.style.top=(y1-6)+'px';
  }
  const series = (vals,cls) => {
    let d='';
    for(let k=a;k<=b;k++) d+=(k===a?'M':'L')+x(k).toFixed(2)+' '+y(vals[k]).toFixed(2);
    svg(g,'path',{d,class:'trace '+cls});
  };
  series(values,'actual');
  series(forecast,'forecast');
  if(detail) {
    for(const k of new Set([actualMin,forecastMin])) {
      const mark=line(x(k),y0,x(k),y1,'vgrid');
      mark.style.stroke = k===actualMin?'#647986':'#bd795e';
    }
    marker(g,x(actualMin),y(values[actualMin]),true,4.5);
    marker(g,x(forecastMin),y(forecast[forecastMin]),false,5.2);
  }
  const track = svg(g,'g',{class:'tracker'});
  graphs.push({a,b,x,y,y0,y1,track,detail});
  const seek = ev => {
    const bounds = box.getBoundingClientRect();
    const pos = (ev.clientX-bounds.left-x0)/(x1-x0);
    go(clamp(Math.round(a+pos*(b-a)),a,b));
  };
  box.onpointerdown = ev => {
    if(ev.target===$('timeline') || ev.button!==0 || !ev.isPrimary) return;
    stop(); box.setPointerCapture(ev.pointerId); seek(ev);
  };
  box.onpointermove = ev => { if(box.hasPointerCapture(ev.pointerId)) seek(ev); };
  box.onpointerup = ev => {
    if(box.hasPointerCapture(ev.pointerId)) {seek(ev);box.releasePointerCapture(ev.pointerId);}
  };
}
function updateCursor(){
  for(const {a,b,x,y,y0,y1,track,detail} of graphs) {
    track.replaceChildren();
    if(index<a || index>b) continue;
    const xx=x(index);
    svg(track,'line',{x1:xx,y1:y0-6,x2:xx,y2:y1+(detail?0:4),class:'cursor'});
    svg(track,'path',{d:'M'+(xx-4)+' '+(y0-6)+'h8l-4 5Z',fill:'#006c6d'});
    marker(track,xx,y(values[index]),true,5);
    marker(track,xx,y(forecast[index]),false,5.5);
  }
}
function drawCharts(){
  graphs.length=0;
  makeChart($('whole'),false); makeChart($('zoom'),true); updateCursor();
}

function go(k) {
  index = clamp(k,0,end);
  $('back').disabled = index===0;
  $('next').disabled = index===end;
  $('time').textContent = '5 月 '+when(index);
  $('time').dateTime = iso(index);
  $('issued').textContent = when(index-h);
  $('issued').dateTime = iso(index-h);
  $('obs').textContent = fmt(values[index]);
  $('pred').textContent = fmt(forecast[index],1);
  $('err').textContent = fmt(forecast[index]-values[index],1);
  $('timeline').value = String(index);
  $('timeline').setAttribute('aria-valuetext',labelTime(index)+' UTC');
  $('position').textContent = (index+1)+' / 144';
  all('.presets button').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.go===index)));
  drawMap();
  updateCursor();
  if(!playing) $('spoken').textContent = labelTime(index)+' UTC，实测 '+fmt(values[index])+'，'+chosen()+' '+h+
    ' 小时预测 '+$('pred').textContent+' 纳特，正边 '+currentFrame.edges.length+' 条';
}
function changeModel(m,lead,k=index) {
  stop(); model=m; h=lead;
  $('model').value=model;
  forecast=models[model].pred[h-1];
  forecastMin=low(forecast);
  const offset=forecastMin-actualMin;
  $('lag').textContent = offset===0?'实测与预测谷值同时出现':'预测谷值'+(offset>0?'滞后 ':'提前 ')+Math.abs(offset)+' 小时';
  $('predMin').textContent = fmt(forecast[forecastMin],1)+' nT';
  $('predMinAt').textContent = when(forecastMin);
  $('peakTime').textContent = labelTime(forecastMin);
  $('forecastKey').dataset.go = $('predmin').dataset.go = String(forecastMin);
  $('lineName').textContent=chosen()+' · '+h+' h 预测';
  all('[data-h]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.h===h)));
  go(k);drawCharts();
}
function playState(on) {
  $('glyph').setAttribute('d',on?'M6 4h4v16H6ZM14 4h4v16h-4Z':'M7 4 20 12 7 20Z');
  $('play').setAttribute('aria-label',on?'暂停':'播放');
  $('play').title=(on?'暂停':'播放')+'（空格）';
}
function stop() {
  if(playing!==null) {clearInterval(playing);playing=null;playState(false);}
}
function togglePlay() {
  if(playing!==null) return stop();
  if(index===end) go(0);
  playState(true);
  playing=setInterval(()=>{ go(index+1); if(index===end)stop(); },760);
}
all('[data-go]').forEach(b=>b.onclick=()=>{stop();go(+b.dataset.go);});
all('[data-h]').forEach(b=>b.onclick=()=>changeModel(model,+b.dataset.h));
$('model').onchange=e=>changeModel(e.target.value,h);
$('timeline').oninput=e=>{stop();go(+e.target.value);};
$('timeline').onpointerdown=()=>stop();
$('back').onclick=()=>{stop();go(index-1);};
$('next').onclick=()=>{stop();go(index+1);};
$('play').onclick=togglePlay;
$('help').onclick=()=>{stop();$('notes').showModal();};
$('closeHelp').onclick=()=>$('notes').close();
$('lrv').onclick=()=>{$('notes').close();go(41);pick(sites.findIndex(s=>s.code==='LRV'));$('station').focus();};
$('trough').onclick=()=>{$('notes').close();pick(-1);changeModel('gnn_dynamic_obs',3,actualMin);$('obsmin').focus();};
document.addEventListener('visibilitychange',()=>{if(document.hidden) stop();});
document.addEventListener('keydown',e=>{
  if($('notes').open || e.metaKey || e.ctrlKey || e.altKey) return;
  if(e.key==='Escape') {stop();pick(-1);return;}
  if(e.target.tagName==='SELECT' || e.target=== $('timeline')) return;
  let target = {ArrowLeft:index-1,ArrowRight:index+1,Home:0,End:end}[e.key];
  if(target!==undefined) {e.preventDefault();stop();go(target);}
  if(e.key===' ' && e.target.tagName!=='BUTTON') {e.preventDefault();togglePlay();}
});
if(document.fullscreenEnabled){
  $('screen').hidden=false;
  $('screen').onclick=async()=>{
    try{
      if(document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    }catch{ $('screen').hidden=true; }
  };
  document.addEventListener('fullscreenchange',()=>{
    $('screen').title=document.fullscreenElement?'退出全屏':'全屏';
    $('screen').setAttribute('aria-label',$('screen').title);
  });
}
makeGrid();
changeModel(model,h);
const resize=new ResizeObserver(()=>{makeGrid();drawMap();drawCharts();});
for(const key of ['map','zoom','whole']) resize.observe($(key));
})();
