/* Math Inside AI — shared mathematics (no randomness at run time: fixed seeds) */
const sig=z=>1/(1+Math.exp(-z));
const mk=s=>()=>{s|=0;s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
const gauss=r=>{let u=0;while(!u)u=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*r())};
const cl=v=>Math.min(.98,Math.max(.02,v));
const DS=(()=>{const r=mk(2026),tr=[],te=[],va=[];
  const push=(a,n,y,mx,my,sd)=>{for(let i=0;i<n;i++)a.push({x:[+cl(mx+gauss(r)*sd).toFixed(2),+cl(my+gauss(r)*sd).toFixed(2)],y})};
  push(tr,22,1,.75,.72,.13);push(tr,22,0,.3,.32,.14);push(te,7,1,.75,.72,.13);push(te,7,0,.3,.32,.14);
  tr.push({x:[.82,.3],y:0,t:'dog with pointed ears'},{x:[.3,.78],y:1,t:'cat with folded ears'});
  te.push({x:[.78,.35],y:0,t:'dog with pointed ears'},{x:[.35,.72],y:1,t:'cat with folded ears'});
  push(va,8,1,.75,.72,.13);push(va,8,0,.3,.32,.14);
  return{tr,te,va}})();
const H=3;
function nInit(seed){const r=mk(seed);return{W1:Array.from({length:H},()=>[gauss(r),gauss(r)]),b1:Array(H).fill(0),W2:Array.from({length:H},()=>gauss(r)),b2:0}}
function fwd(n,x){const z1=n.W1.map((w,j)=>w[0]*x[0]+w[1]*x[1]+n.b1[j]),h=z1.map(sig);let z2=n.b2;for(let j=0;j<H;j++)z2+=n.W2[j]*h[j];return{z1,h,z2,p:sig(z2)}}
const bce=(p,y)=>{const q=Math.min(1-1e-12,Math.max(1e-12,p));return-(y*Math.log(q)+(1-y)*Math.log(1-q))};
function lossOf(n,d){return d.reduce((s,o)=>s+bce(fwd(n,o.x).p,o.y),0)/d.length}
function grad(n,d){const g={W1:n.W1.map(()=>[0,0]),b1:Array(H).fill(0),W2:Array(H).fill(0),b2:0};
  for(const s of d){const{h,p}=fwd(n,s.x),dz2=p-s.y;g.b2+=dz2;
    for(let j=0;j<H;j++){g.W2[j]+=dz2*h[j];const dz1=dz2*n.W2[j]*h[j]*(1-h[j]);g.W1[j][0]+=dz1*s.x[0];g.W1[j][1]+=dz1*s.x[1];g.b1[j]+=dz1}}
  const k=1/d.length;g.b2*=k;for(let j=0;j<H;j++){g.W2[j]*=k;g.W1[j][0]*=k;g.W1[j][1]*=k;g.b1[j]*=k}return g}
function step(n,g,lr){for(let j=0;j<H;j++){n.W2[j]-=lr*g.W2[j];n.W1[j][0]-=lr*g.W1[j][0];n.W1[j][1]-=lr*g.W1[j][1];n.b1[j]-=lr*g.b1[j]}n.b2-=lr*g.b2}
function epoch(n,d,lr){step(n,grad(n,d),lr);return lossOf(n,d)}
const acc=(n,d)=>d.filter(s=>(fwd(n,s.x).p>=.5)==(s.y==1)).length/d.length;
const clone=n=>JSON.parse(JSON.stringify(n));
/* the network shown on page 1: seed 1, learning rate 2 (chosen with the validation set in the 90 experiments) */
const TRAIN={seed:1,lr:2,epochs:300};
function trainedNet(){const n=nInit(TRAIN.seed);for(let e=0;e<TRAIN.epochs;e++)epoch(n,DS.tr,TRAIN.lr);return n}
const fmt=(v,d=2)=>{const s=Math.abs(v).toFixed(d);return(v<0&&+s!==0?'−':'')+s};
const fmp=(v,d=2)=>v<0&&+Math.abs(v).toFixed(d)!==0?'('+fmt(v,d)+')':fmt(v,d);
const pct=(v,d=1)=>(v*100).toFixed(d)+'%';
if(typeof module!=='undefined')module.exports={sig,DS,H,nInit,fwd,bce,lossOf,grad,step,epoch,acc,clone,TRAIN,trainedNet,fmt};
