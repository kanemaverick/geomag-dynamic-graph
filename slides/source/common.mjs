import { Presentation, PresentationFile } from '@oai/artifact-tool';
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import sharp from 'sharp';
const here=path.dirname(fileURLToPath(import.meta.url));
const tools=path.join(process.env.SKILL_DIR,'container_tools');
const {makeSpeakerNotesParagraphs, resolvePresentationFont, finalizePresentation}=await import(pathToFileURL(path.join(tools, 'artifact_tool_utils.mjs')).href);
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(path.join(tools, 'native_layout_slots.mjs')).href);
sharp.concurrency(1); sharp.cache(false);
export const ink='#152D3B', ocean='#114D73', jade='#006D6B', rust='#AF4224', muted='#475F6D', mist='#EBF4F2';
const family=resolvePresentationFont({fontFamily:'PingFang SC'});
const fontPolicy={basis:'design',families:[family]};
export const title='地磁台站动态耦合与磁暴短时预警';
export const subtitle='全球 68 站与 SuperMAG 极区观测的图神经网络检验';
const box=(left,top,width,height)=>({left,top,width,height});
const style=(size,color,bold=false,alignment='left',extra={})=>({fontSize:size+'pt',typeface:family,bold,color,alignment,autoFit:'none',wrap:'none',verticalAlignment:'middle',insets:0,...extra});
const cleanHeading=t=>{if (/[。.：:；;]$/.test(t.trim()))throw Error('Heading punctuation '+t);return t};
const build=path.join(here,'build');
export function createTalk(tableOwners,total=13){
 const requirements={explicitTotalSlideCount:total, requiredNativeTableOwnerSlides:tableOwners,requiredNativeChartOwnerSlides:[],
    layoutArgs:['--cover-role','explicit_hybrid']};
 const deck=Presentation.create({slideSize:{width:1280,height:720}});
 deck.theme.defaultFont=family;
 deck.theme.colorScheme={name:'地磁观测',themeColors:{accent1:jade,accent2:ocean,accent3:rust,accent4:'#477E97',accent5:'#779D9C',accent6:'#D09B73',bg1:'#FFFFFF',bg2:mist,tx1:ink,tx2:muted,dk1:ink,dk2:ocean,lt1:'#FFFFFF',lt2:mist,hlink:ocean,folHlink:jade}};
 const newPageLayout=(cover)=>{
   const master=deck.masters.add(cover?'封面':'课堂汇报');
   const layout=deck.layouts.add(cover?'五月磁暴':'研究结果');
   layout.setParentLayoutId(master.id);
   const slot=(name,type,index,position,style)=>defineLayoutSlot(layout,{name,type,index,position,style});
   const head=slot('Title','title',0,cover?box(45,35,1190,88):box(60,26,1160,66),cover?style(46,ink,true,'center'):style(32,ink,true));
   const sub=slot('Subtitle','subtitle',1,cover?box(50,126,1180,66):box(60,100,1160,53),cover?style(23,jade,false,'center'):style(18.5,jade));
   const source=slot('Source','body',2,cover?box(50,663,1180,34):box(60,663,1095,34),style(11,muted,false,cover?'center':'left',{italic:true}));
   if(!cover)addSlideNumber(master,{position:box(1170,662,50,36),style:style(12,muted,false,'right')});
   return {head,sub,source,layout};
 };
 const layouts=[newPageLayout(true),newPageLayout(false)];
 const makeSlide=(data)=>{
    const {head,sub,source,layout}=layouts[deck.slides.items.length?1:0];
    const slide=deck.slides.add({layoutId:layout.id});slide.background.fill='#FFFFFF';
    for(const [slot,text] of [[head,cleanHeading(data.title)],[sub,cleanHeading(data.sub)],[source,data.credit]])fillLayoutSlot(slide,slot,text);
    slide.speakerNotes.text=makeSpeakerNotesParagraphs({cues:data.cues,sources:data.sources});
    return slide;
 };
 const save=async(version)=>{
   if(!/^[a-z\d_-]+$/.test(version))throw Error('Use a distinct lowercase revision name');
   await fs.mkdir(build,{recursive:true});await fs.mkdir(path.join(here,'checked'),{recursive:true});
   const candidatePath=path.join(build,version+'-draft.pptx');
   const finalPath=path.join(here,'checked',version+'.pptx');
   await (await PresentationFile.exportPptx(deck)).save(candidatePath);
   await finalizePresentation({...requirements,workspaceDir:here,candidatePath,finalPath,
     pythonExecutable:process.env.RUNTIME_PYTHON,
     integrityValidatorPath:path.join(tools,'inspect_presentation_package_integrity.py'),
     layoutValidatorPath:path.join(tools,'inspect_presentation_layout_geometry.py'),
     layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',...requirements.layoutArgs,
       ...tableOwners.flatMap(n=>['--require-native-table-slide',String(n)])],
     fontPolicy,verifyArtifactToolImport:true,receiptPath:path.join(build,version+'.validation.json')});
   console.log('Finalized',finalPath, 'pages',deck.slides.items.length);
 };
 return {makeSlide,save};
}
export const body=(slide,name,text,x,y,w,h,size=19,color=ink,bold=false,align='left')=>{
 if(name==='Panel heading')cleanHeading(text);
 const shape=slide.shapes.add({name,geometry:'textbox',position:box(x,y,w,h),fill:'none',line:{style:'solid',fill:'none',width:0}});
 shape.text=text;shape.text.style=style(size,color,bold,align);
 return shape;
};
export async function plate(slide,name,alt,x,y,w,h,extract=null){
 const file=path.join(here,'assets',name+'.png');
 const png=await fs.readFile(file);
 const {width,height}=await sharp(png).metadata();
 const b=extract?await sharp(png).extract({left:extract[0],top:extract[1],width:extract[2],height:extract[3]}).png().toBuffer():png;
 const W=extract?extract[2]:width,H=extract?extract[3]:height,k=Math.min(w/W,h/H);
 const position=box(x+(w-W*k)/2,y+(h-H*k)/2,W*k,H*k);
 slide.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',alt,fit:'contain',position});
}
export function tab(slide,values,x,y,widths,heights,opt={}){
 const n=values.length,m=values[0].length;
 if(n!==heights.length||m!==widths.length||values.some(a=>a.length!==m))throw Error('Table dimensions');
 const sum=a=>a.reduce((s,v)=>s+v,0);
 const table=slide.tables.add({rows:n,columns:m,left:x,top:y,width:sum(widths),height:sum(heights),columnWidths:widths,values});
 table.styleOptions={headerRow:false,firstColumn:false,lastColumn:false,totalRow:false,bandedRows:false,bandedColumns:false};
 const no={style:'solid',width:0,fill:'none'};
 const line={style:'solid',width:1,fill:'#C6D6DB'};
 const theme={style:'solid',width:1.6,fill:jade};
 for(let r=0;r<n;r++){
    table.rows[r].height=heights[r];
    for(let c=0;c<m;c++){
       const cell=table.getCell(r,c);
       const emph=r===opt.highlight, isHead=r===0;
       const margins={top:2,bottom:2,left:opt.pad??12,right:opt.pad??12};
       const borders={left:no,right:no,top:isHead?theme:no,bottom:isHead?theme:line};
       const fill=emph?mist:'#FFFFFF';
       table.cells.block({row:r,column:c,rowCount:1,columnCount:1}).assign({margins,borders,anchor:'center',fill});
       const sz=isHead?(opt.header??17):(opt.size??18);
       cell.text.style=style(sz,emph?jade:isHead?ink:opt.color?.(r,c)??ink,isHead||emph,opt.align?.[c]??(c?'right':'left'));
    }
 }
 return table;
}
