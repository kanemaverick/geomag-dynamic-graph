// Local browser checks only. Playwright and an installed Chromium browser are test tools.
const {chromium}=require("playwright");
const {join,resolve,dirname}=require("node:path");
const {pathToFileURL}=require("node:url");
const fs=require("node:fs");
const assert=require("node:assert/strict");
const file=resolve(process.argv[2] || join(__dirname,"storm.html"));
const out=dirname(file), url=pathToFileURL(file).href;
const errors=[], requests=[];
const limits={width:1440,height:940};
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH || undefined,
   args:["--disable-background-networking","--disable-gpu","--num-raster-threads=1","--renderer-process-limit=1","--single-process","--no-zygote"]});
 try{
  const ctx=await browser.newContext({viewport:limits,locale:"zh-CN",timezoneId:"Asia/Shanghai",
      offline:true,serviceWorkers:"block",deviceScaleFactor:1});
  const p=await ctx.newPage();
  p.setDefaultTimeout(4200);
  p.on("request",r=>{if(r.url()!==url)requests.push(r.url().split(":")[0]);});
  p.on("pageerror",e=>errors.push(e.message));
  p.on("console",m=>{if(["error","warning"].includes(m.type()))errors.push(m.text().slice(0,140));});
  await p.goto(url,{waitUntil:"load"});
  const id=k=>p.locator("#"+k);
  const frame=()=>p.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done()))));
  const size=async(width,height)=>{
    await p.setViewportSize({width,height}); await frame();
    const result=await p.evaluate(()=>{
      let bad=[];
      if(innerWidth>=1024 && innerHeight>=720 && document.querySelector("#whole").getBoundingClientRect().bottom>innerHeight+1)
        bad.push(["time axis below fold",document.querySelector("#whole").getBoundingClientRect().bottom]);
      for(const el of document.querySelectorAll("header,.sheet,main,h1,button,.stationline,.mapHead,.when,.mapbox,.troughs,.readhead,.modelrow,.legend,.numbers,.troughs strong,dd,.plot,.clock,.charthead")) {
        const r=el.getBoundingClientRect();
        if(r.width && (r.left<-.5 || r.right>innerWidth+.5 || (el.scrollWidth-el.clientWidth>2 && !el.classList.contains("plot"))))
          bad.push([el.id||el.className||el.nodeName,Math.round(r.left),Math.round(r.right),el.scrollWidth-el.clientWidth]);
      }
      const seen=[];
      for(const s of ["#whole","#zoom"]){
        const bounds=document.querySelector(s).getBoundingClientRect();
        const labels=Array.from(document.querySelectorAll(s+" text")).map(t=>t.getBoundingClientRect());
        for(const [i,r] of labels.entries()){
          if(r.left<0 || r.right>innerWidth || r.top<bounds.top-3 || r.bottom>bounds.bottom+3)bad.push([s,"tick off plot",i]);
          for(const v of labels.slice(0,i))if(v.right>r.left+1&&r.right>v.left+1&&v.bottom>r.top+1&&r.bottom>v.top+1)bad.push([s,"overlap",i]);
        }
        seen.push([Math.round(bounds.width),Math.round(bounds.height)]);
      }
      return {width:innerWidth,scrollW:document.documentElement.scrollWidth,pageH:document.body.scrollHeight,plot:seen,bad};
    });
    console.log("Viewport",JSON.stringify(result));
    return result;
  };
  const screen=async name=>p.screenshot({path:join(out,name+".png"),fullPage:true,animations:"disabled"});
  const reports=[];
  await frame();console.log("Chromium",browser.version());
  reports.push(await size(1440,940)); await screen("desktop");
  for(const [w,h] of [[1366,768],[1280,720],[1024,768],[960,720],[768,1024],[700,900],[360,800],[320,720],[390,844]])reports.push(await size(w,h));
  await id("obsmin").click(); await p.mouse.move(0,0); await frame();
  await screen("narrow");
  assert.equal(await id("time").textContent(),"5 月 11 日 03:00");
  assert.equal(await id("issued").textContent(),"11 日 00:00");
  assert.equal(await id("pred").textContent(),"−272.2");
  assert.equal(await id("err").textContent(),"+133.8");
  await id("help").click();await id("lrv").click();
  assert.equal(await p.locator("#links path.linked").count(),28);
  assert.match(await id("stationInfo").textContent(),/度 28/);
  await id("clear").click();await p.locator('[data-h="2"]').click();
  await id("model").selectOption("gnn_identity");
  await id("forecastKey").click();await frame();
  assert.equal(await id("time").textContent(),"5 月 11 日 04:00");
  await id("help").click();await id("trough").click();await frame();
  await size(1440,940);
  await id("help").click();await p.keyboard.press("Escape");
  assert.equal(await id("notes").evaluate(d=>d.open),false);
  await id("timeline").focus(); await p.keyboard.press("ArrowRight");
  assert.equal(await id("timeline").inputValue(),"51");
  await p.keyboard.press("End");assert.equal(await id("timeline").inputValue(),"143");
  await p.keyboard.press("Home");assert.equal(await id("timeline").inputValue(),"0");
  await id("next").click();await p.keyboard.press("ArrowRight");assert.equal(await id("timeline").inputValue(),"2");
  await id("back").click();assert.equal(await id("timeline").inputValue(),"1");
  await id("play").click();await p.waitForFunction(()=>+document.querySelector("#timeline").value>1);
  await id("play").click();assert.equal(await id("play").getAttribute("aria-label"),"播放");
  const plot=await id('whole').boundingBox();
  const at=i=>plot.x+44+(plot.width-60)*i/143;
  await p.mouse.click(at(41),plot.y+45);
  assert.equal(await id('timeline').inputValue(),'41');
  await p.locator('#dots [data-code="LRV"]').click();
  assert.equal(await p.locator("#links .linked").count(),28);
  await p.keyboard.press("Escape");assert.equal(await id('station').inputValue(),'-1');
  await p.mouse.move(at(41),plot.y+45);await p.mouse.down();await p.mouse.move(at(53),plot.y+60,{steps:4});await p.mouse.up();
  assert.equal(await id("timeline").inputValue(),"53");
  const zoom=await id("zoom").boundingBox();
  await p.mouse.click(zoom.x+34+(zoom.width-44)*(50-32)/29,zoom.y+32);
  assert.equal(await id("timeline").inputValue(),"50");
  console.log("PASS dialogs, keyboard, step/play/pause, station selection, time presets, both plots");
  const results=await p.evaluate(()=>{
    const $=id=>document.getElementById(id);
    const data=JSON.parse($("data").textContent);
    const num=id=>Number($(id).textContent.replace("−","-").replace(/ nT|%/g,""));
    const check=(q,m)=>{if(!q)throw Error(m);};
    const set=(id,val,name)=>{$(id).value=val;$(id).dispatchEvent(new Event(name));};
    let crossings=0, links=0, tests=0;
    for(const [name,model] of Object.entries(data.models)) {
      set("model",name,"change");
      for(let lead=1;lead<=3;lead++) {
        document.querySelector('[data-h="'+lead+'"]').click();
        const series=model.pred[lead-1], min=series.indexOf(Math.min(...series));
        check(+$("forecastKey").dataset.go===min && Math.abs(num("predMin")-series[min])<=.05001,"minimum "+name);
        $("forecastKey").click();
        check(+$("timeline").value===min && $("peakTime").textContent==='11 日 0'+(min-47)+' 时',"jump to global minimum "+name);
        for(const ix of [0,41,43,50,53,143]) {
          set("timeline",ix,"input");
          const clock=Date.UTC(2024,4,9,1+ix-lead);
          check(Date.parse($("issued").dateTime)===clock && Date.parse($("time").dateTime)===clock+3600000*lead,"clock "+ix);
          check(Math.abs(num("pred")-series[ix])<=.05001 && Math.abs(num("err")-series[ix]+data.frames[ix].dst)<=.05001,"forecast display "+name);
          tests++;
        }
      }
    }
    set("model","gnn_dynamic_obs","change");
    for(const [ix,f] of data.frames.entries()){
      set("timeline",ix,"input");
      const paths=Array.from($("links").children), dots=Array.from($("dots").children);
      check(paths.length===f.edges.length && dots.length===f.active.length && num("obs")===f.dst,"frame "+ix);
      check(num("active")===f.active.length && num("edges")===f.edges.length && num("pairs")===f.pairs &&
            Math.abs(num("density")-100*f.edges.length/f.pairs)<=.05001,"stats "+ix);
      const degree=data.sites.map(()=>0);
      for(const [k,path] of paths.entries()){
        const [a,b]=f.edges[k];degree[a]++;degree[b]++;
        check(a===+path.dataset.a && b===+path.dataset.b,"edge keys");
        const segments=path.getAttribute("d").slice(1).split('M').map(e=>e.split(/[L ]/).map(Number));
        const [p,q]=[data.sites[a],data.sites[b]],dx=Math.abs(p.lon-q.lon);
        const wrap=dx>180;crossings+=wrap;links++;
        check(segments.length===1+Number(wrap),"dateline "+ix);
        const first=segments[0],last=segments.at(-1);
        check(first[0]===3*(180+p.lon) && first[1]===3*(90-p.lat) && last[2]===3*(180+q.lon) && last[3]===3*(90-q.lat),"coordinates "+ix);
        if(wrap)check(Math.abs(first[2]-last[0])===1080 && first[3]===last[1],"seam "+ix);
        check(Math.abs(segments.reduce((v,a)=>v+Math.abs(a[0]-a[2]),0)-3*Math.min(dx,360-dx))<1e-8,"shortest "+ix);
      }
      for(const g of dots){
        const j=+g.dataset.id, s=data.sites[j];
        check(f.active.includes(j) && +g.dataset.degree===degree[j],"degree "+ix);
        check(g.getAttribute('transform')==='translate('+((180+s.lon)*3)+' '+((90-s.lat)*3)+')',"site location");
      }
      check($("whole").querySelector(".tracker line") && $("zoom").querySelectorAll(".tracker line").length===Number(ix>=32&&ix<=61),"cursor "+ix);
    }
    return {links,crossings,tests,hours:data.frames.length};
  });
  console.log("PASS",JSON.stringify(results));
  await frame();
  console.log("External requests",JSON.stringify(requests),"console/page errors",JSON.stringify(errors));
  assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
  assert.ok(reports.every(s=>s.width===s.scrollW && s.bad.length===0),"layout overflow");
  console.log("PASS all tested viewports and offline checks");
 } finally{await browser.close();}
})().catch(e=>{console.error(e.message);process.exitCode=1;});
