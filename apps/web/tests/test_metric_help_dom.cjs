// DOM event regression only, not real browser automation or visual verification.
const fs=require('fs'),vm=require('vm'),assert=require('assert/strict'),path=require('path');
const web=path.resolve(__dirname,'..');
const help=JSON.parse(fs.readFileSync(path.join(web,'metric_help.json'),'utf8'));
class Node {
  constructor(tag){this.tag=tag;this.dataset={};this.style={};this.attrs={};this.children=[];this.handlers={};this.hidden=false;this.classList={add:()=>{}};}
  appendChild(child){this.children.push(child);child.parent=this;}
  querySelector(s){return this.children.find(c=>c.tag==='button'&&(s==='button'||c.dataset.metricHelp))||this.children.map(c=>c.querySelector(s)).find(Boolean)||null;}
  closest(){return this.dataset.metricHelp?this:this.parent?.closest()||null;}
  contains(n){return n===this||this.children.some(c=>c.contains(n));}
  setAttribute(k,v){this.attrs[k]=v;}
  removeAttribute(k){delete this.attrs[k];}
  addEventListener(k,fn){(this.handlers[k]||=[]).push(fn);}
  getBoundingClientRect(){return {left:120,top:180,bottom:210};}
  get offsetWidth(){return 380;}
  get offsetHeight(){return 170;}
}
function button(k){const n=new Node('button');n.dataset={metricKey:k,metricHelp:help[k].formula};n.title=n.dataset.metricHelp;return n;}
function cell(b){const n=new Node('td');if(b)n.appendChild(b);return n;}
const cb=button('coverage'),pb=button('precision'),cv=cell(),pv=cell();
const tables=[{rows:[{cells:[cell(),cell(cb)]},{cells:[cell(),cv]}]},{rows:[{cells:[cell(),cell()]},{cells:[cell(pb),pv]}]}];
const body=new Node('body'),document=new Node('document'),window=new Node('window');
document.body=body;document.createElement=t=>new Node(t);document.querySelectorAll=s=>s==='table'?tables:[cb,pb];
window.innerWidth=800;window.innerHeight=600;
vm.runInNewContext(fs.readFileSync(path.join(web,'static/metric_help.js'),'utf8'),{document,window,setTimeout,clearTimeout});
const tip=body.children[0],emit=(o,t,target,extra={})=>(o.handlers[t]||[]).forEach(fn=>fn({target,...extra}));
assert.equal(cv.dataset.metricHelp,help.coverage.formula);assert.equal(pv.dataset.metricHelp,help.precision.formula);assert.equal(cv.tabIndex,0);
emit(document,'mouseover',pv);assert.equal(tip.hidden,false);assert.equal(tip.textContent,help.precision.formula);
assert.equal(tip.style.position,'fixed');assert.equal(tip.style.background,'#172738');
emit(document,'keydown',pv,{key:'Escape'});assert.equal(tip.hidden,true);
emit(document,'focusin',cv);assert.equal(tip.textContent,help.coverage.formula);
emit(window,'scroll',tip);assert.equal(tip.hidden,false);
emit(document,'click',new Node('outside'));assert.equal(tip.hidden,true);
emit(document,'click',pv);assert.equal(tip.hidden,false);
emit(window,'resize',window);assert.equal(tip.hidden,true);
assert.equal(pb.title,help.precision.formula);assert.ok(parseInt(tip.style.left)>=12);
console.log('PASS: numeric cell definitions; hover/focus/click; Esc/outside; cached-CSS fallback; native titles');
