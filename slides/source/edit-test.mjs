// Save only the disposable test, never touch the release.
import {PresentationFile, FileBlob} from '@oai/artifact-tool';
import assert from 'node:assert/strict';
const rev=process.argv[2];
const copy='build/'+rev+'-exercise.pptx';
const load=async file=>PresentationFile.importPptx(await FileBlob.load(file));
const originals=await load('checked/'+rev+'.pptx');
const tableCells=[[3,2,4],[5,1,3],[6,6,4],[12,3,7],[13,2,4]];
for(const [i,r,c] of tableCells){
 const t=originals.slides.items[i-1].tables.items[0];
 assert(t);
 t.cells.set(0,0,'首格试改');
 t.cells.set(r,c,'末格试改');
}
const standard=originals.slides.items[1].layout;
const slideMembers=originals.slides.items.filter(s=>s.layout.id===standard.id);
assert.equal(slideMembers.length,12);
const target=standard.placeholders.getAll().find(e=>e.name==='Title');
assert(target);const {left,top,width,height}=target.position;
assert.equal(left,60);target.position={left:68,top,width,height};
await (await PresentationFile.exportPptx(originals)).save(copy);
const reopened=await load(copy);
const checked=await reopened.inspect({select:'$.slides[*]',include:['index','elements.kind','elements.text','elements.name']});
for(const [i,r,c] of tableCells){
 const t=reopened.slides.items[i-1].tables.items[0];
 const a=t.getCell(0,0).text.toString(),b=t.getCell(r,c).text.toString();
 console.log('Table',i,a,b);assert.equal(a,'首格试改');assert.equal(b,'末格试改');
}
for(const s of reopened.slides.items.slice(1)){
 const slot=s.layout.placeholders.getAll().find(e=>e.name==='Title');
 assert.equal(slot.position.left,68);
}
const cover=reopened.slides.items[0].layout.placeholders.getAll().find(e=>e.name==='Title');
assert.equal(cover.position.left,45);
console.log('Checked 10 edited native cells and one layout shared by 12 slides in disposable copy.');
