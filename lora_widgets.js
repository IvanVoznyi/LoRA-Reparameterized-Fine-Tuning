/* ======================================================================
   Interactive LoRA lab: everything below runs in the page. Real matrices, real gradients, Adam, a Jacobi SVD.
   The toy problem: an 8x8 trained weight W0 must become W0 + dW*, a change with a chosen rank (plus optional
   full-rank noise, like the changes full fine-tuning made in chapter 11). Error = ||W' - (W0 + dW*)||^2 / ||dW*||^2.
   ====================================================================== */
function rng(seed){ let s=(seed>>>0)||1; return ()=>{ s^=s<<13; s>>>=0; s^=s>>>17; s^=s<<5; s>>>=0; return s/4294967296; }; }
function randn(r){ let u=0; while(!u) u=r(); return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*r()); }
const Zm=(m,n)=>Array.from({length:m},()=>new Float64Array(n));
const mat=(m,n,f)=>{ const M=Zm(m,n); for(let i=0;i<m;i++) for(let j=0;j<n;j++) M[i][j]=f(i,j); return M; };
const tr=M=>mat(M[0].length,M.length,(i,j)=>M[j][i]);
function mm(A,B){ const m=A.length,k=B.length,n=B[0].length,C=Zm(m,n); for(let i=0;i<m;i++) for(let p=0;p<k;p++){ const a=A[i][p]; if(a) for(let j=0;j<n;j++) C[i][j]+=a*B[p][j]; } return C; }
const madd=(A,B,b=1)=>mat(A.length,A[0].length,(i,j)=>A[i][j]+b*B[i][j]);
const msc=(A,s)=>mat(A.length,A[0].length,(i,j)=>A[i][j]*s);
const fro2=A=>{ let t=0; for(const r of A) for(const v of r) t+=v*v; return t; };
const rnorm=row=>Math.sqrt(row.reduce((t,v)=>t+v*v,0));
function svd(M){ /* one-sided Jacobi: M = U diag(S) V^T, singular values sorted, largest first */
  const m=M.length,n=M[0].length, A=mat(m,n,(i,j)=>M[i][j]), V=mat(n,n,(i,j)=>i===j?1:0);
  for(let sweep=0;sweep<40;sweep++){ let off=0;
    for(let p=0;p<n-1;p++) for(let q=p+1;q<n;q++){
      let a=0,b=0,c=0; for(let i=0;i<m;i++){ a+=A[i][p]*A[i][p]; b+=A[i][q]*A[i][q]; c+=A[i][p]*A[i][q]; }
      if(Math.abs(c)<=1e-14*Math.sqrt(a*b) || c===0) continue;
      off=Math.max(off,Math.abs(c)/Math.sqrt(a*b));
      const z=(b-a)/(2*c), t=(z>=0?1:-1)/(Math.abs(z)+Math.sqrt(1+z*z)), cs=1/Math.sqrt(1+t*t), sn=cs*t;
      for(let i=0;i<m;i++){ const x=A[i][p],y=A[i][q]; A[i][p]=cs*x-sn*y; A[i][q]=sn*x+cs*y; }
      for(let i=0;i<n;i++){ const x=V[i][p],y=V[i][q]; V[i][p]=cs*x-sn*y; V[i][q]=sn*x+cs*y; }
    }
    if(off<1e-12) break;
  }
  const S=[...Array(n)].map((_,j)=>{ let t=0; for(let i=0;i<m;i++) t+=A[i][j]*A[i][j]; return Math.sqrt(t); });
  const ord=[...Array(n).keys()].sort((x,y)=>S[y]-S[x]);
  return { U:mat(m,n,(i,k)=>S[ord[k]]>1e-300?A[i][ord[k]]/S[ord[k]]:0), S:ord.map(j=>S[j]), V:mat(n,n,(i,k)=>V[i][ord[k]]) };
}
function problem(seed, R, noise){
  const g=rng(seed), n=8;
  const W0=mat(n,n,()=>randn(g)/Math.sqrt(n));
  const U=svd(mat(n,n,()=>randn(g))).U, V=svd(mat(n,n,()=>randn(g))).V;
  let D=Zm(n,n);
  for(let k=0;k<R;k++){ const s=Math.pow(0.6,k); for(let i=0;i<n;i++) for(let j=0;j<n;j++) D[i][j]+=s*U[i][k]*V[j][k]; }
  D=madd(D, mat(n,n,()=>randn(g)/Math.sqrt(n)), noise*0.35);
  D=msc(D, 0.7*Math.sqrt(fro2(W0)/fro2(D)));
  const S=svd(D).S, tot=S.reduce((t,v)=>t+v*v,0);
  return { n, W0, D, Wt:madd(W0,D), Dsv:S, best:r=>S.slice(r).reduce((t,v)=>t+v*v,0)/tot };
}
function adam(st, key, P, G, lr){
  const s=st[key]||(st[key]={m:P.map(r=>new Float64Array(r.length)), v:P.map(r=>new Float64Array(r.length))});
  const b1=0.9,b2=0.999,t=st.t+1, c1=1-Math.pow(b1,t), c2=1-Math.pow(b2,t);
  for(let i=0;i<P.length;i++) for(let j=0;j<P[i].length;j++){
    const g=G[i][j]; s.m[i][j]=b1*s.m[i][j]+(1-b1)*g; s.v[i][j]=b2*s.v[i][j]+(1-b2)*g*g;
    P[i][j]-=lr*(s.m[i][j]/c1)/(Math.sqrt(s.v[i][j]/c2)+1e-8);
  }
}
class Adapter {
  /* kind: lora | rslora | dora | pissa | loraplus. The same maths as lora.py's LoRALinear. */
  constructor(kind, P, r, alpha, lr, ratio, seed){
    const n=P.n, g=rng(seed), b=1/Math.sqrt(n);
    Object.assign(this,{kind,P,r,st:{t:0},hist:[1],dead:false});
    this.s = kind==='rslora' ? alpha/Math.sqrt(r) : alpha/r;
    this.A=mat(r,n,()=>(2*g()-1)*b); this.B=Zm(n,r); this.base=P.W0;
    this.lrA=lr; this.lrB= kind==='loraplus' ? lr*ratio : lr;
    if(kind==='pissa'){
      const d=svd(P.W0); this.Wsv=d.S;
      this.A=mat(r,n,(k,j)=>Math.sqrt(d.S[k]/this.s)*d.V[j][k]);
      this.B=mat(n,r,(i,k)=>d.U[i][k]*Math.sqrt(d.S[k]/this.s));
      this.P0=msc(mm(this.B,this.A), this.s);                    // what the adapter holds at the start
      this.base=madd(P.W0, this.P0, -1);                         // the frozen weight is now the residual
    }
    if(kind==='dora'){ this.m=[Float64Array.from(P.W0.map(rnorm))]; this.m0=Array.from(this.m[0]); }
    this.hist=[this.err()];
  }
  Vw(){ return madd(this.base, mm(this.B,this.A), this.s); }
  W(){ const V=this.Vw(); if(this.kind!=='dora') return V; return V.map((row,i)=>{ const nr=rnorm(row); return row.map(v=>v*this.m[0][i]/nr); }); }
  delta(){ return madd(this.W(), this.P.W0, -1); }
  err(){ return fro2(madd(this.W(), this.P.Wt, -1))/fro2(this.P.D); }
  offErr(){ return Math.sqrt(fro2(madd(this.base, this.P.W0, -1))); }
  step(){
    if(this.dead) return;
    const P=this.P, Wc=this.W(), z=fro2(P.D);
    let G=mat(P.n,P.n,(i,j)=>2*(Wc[i][j]-P.Wt[i][j])/z), dm=null;
    if(this.kind==='dora'){
      const V=this.Vw(), nr=V.map(rnorm);
      dm=[Float64Array.from(V.map((row,i)=>row.reduce((t,v,j)=>t+G[i][j]*v,0)/nr[i]))];
      G=G.map((row,i)=>row.map(v=>v*this.m[0][i]/nr[i]));     // the norm is treated as a constant, as in DoRA
    }
    const dB=msc(mm(G,tr(this.A)),this.s), dA=msc(mm(tr(this.B),G),this.s);
    adam(this.st,'A',this.A,dA,this.lrA); adam(this.st,'B',this.B,dB,this.lrB);
    if(dm) adam(this.st,'m',this.m,dm,this.lrA);
    this.st.t++;
    const e=this.err(); this.hist.push(e);
    if(!isFinite(e) || e>50) this.dead=true;
  }
}
/* ---------------- drawing helpers ---------------- */
const TIP=(()=>{ const d=document.createElement('div'); d.className='lz-tip'; d.setAttribute('role','tooltip'); document.body.appendChild(d); return d; })();
function showTip(e, html, area){
  TIP.innerHTML=html; TIP.style.display='block';
  const vw=document.documentElement.clientWidth, vh=document.documentElement.clientHeight;
  const ar=area ? area.getBoundingClientRect() : {left:0, right:vw};
  const lo=Math.max(8, ar.left), hi=Math.min(vw-8, ar.right);           // stay inside the widget's own box
  TIP.style.maxWidth=Math.min(380, hi-lo)+'px';
  const pad=16, w=TIP.offsetWidth, h=TIP.offsetHeight; let x=e.clientX+pad, y=e.clientY+pad;
  if(x+w>hi || e.clientX>lo+(hi-lo)*0.55) x=e.clientX-w-pad; x=Math.max(lo,Math.min(x,hi-w));
  if(y+h>vh-8) y=e.clientY-h-pad; y=Math.max(8,y);
  TIP.style.left=x+'px'; TIP.style.top=y+'px';
}
function hideTip(){ TIP.style.display='none'; TIP.dataset.k=''; }
document.addEventListener('keydown', e=>{ if(e.key==='Escape') hideTip(); });
document.addEventListener('click', e=>{ if(!e.target.closest('.lz-info')) hideTip(); });
function tipOn(node, fn){ node.addEventListener('mousemove', e=>{ const h=fn(e); if(h) showTip(e,h,node.closest('.widget')||node.closest('.col')); }); node.addEventListener('mouseleave', hideTip); }
function heatmap(box, rows, cols, label, cell, opts){
  opts=opts||{};
  cell = cell || Math.max(9, Math.min(20, Math.floor(150/Math.max(rows,cols))));
  const wrap=document.createElement('div'); wrap.className='lz-hm';
  const boxd=document.createElement('div'); boxd.className='lz-box'; boxd.style.height=(cell*Math.max(rows,cols))+'px'; wrap.appendChild(boxd);
  const svg=document.createElementNS(NS,'svg'); svg.setAttribute('width',cols*cell); svg.setAttribute('height',rows*cell);
  svg.setAttribute('viewBox',`0 0 ${cols*cell} ${rows*cell}`); boxd.appendChild(svg);
  const cap=document.createElement('div'); cap.className='lz-cap'; cap.innerHTML=label; wrap.appendChild(cap); box.appendChild(wrap);
  const R=[]; for(let i=0;i<rows;i++) for(let j=0;j<cols;j++){ const t=el('rect',{x:j*cell+0.5,y:i*cell+0.5,width:cell-1,height:cell-1,rx:2},svg); t.dataset.i=i; t.dataset.j=j; R.push(t); }
  let M=null, hl=new Set(), fills=[];
  const paint=k=>{ R[k].setAttribute('style',fills[k]+(hl.has(k)?';stroke:var(--ink);stroke-width:2.5':';stroke:var(--rule);stroke-width:.5')); };
  const api={ cap, wrap,
    set(Mx, mx){ M=Mx; mx=mx||1e-9; for(let i=0;i<rows;i++) for(let j=0;j<cols;j++){ const v=M[i][j], p=Math.round(Math.min(1,Math.abs(v)/mx)*100), k=i*cols+j;
      fills[k]=`fill:color-mix(in srgb, var(${v>=0?'--accent':'--old'}) ${p}%, var(--sheet))`; paint(k); } },
    highlight(list){ const old=hl; hl=new Set(list.map(([i,j])=>i*cols+j)); new Set([...old,...hl]).forEach(k=>{ if(fills[k]) paint(k); }); } };
  tipOn(svg, e=>{ const t=e.target; if(!t.dataset || t.dataset.i===undefined || !M) return null; const i=+t.dataset.i, j=+t.dataset.j;
    if(opts.onCell) opts.onCell(i,j); else api.highlight([[i,j]]); return opts.cell ? opts.cell(i,j,M[i][j]) : `${M[i][j].toFixed(4)}`; });
  svg.addEventListener('mouseleave', ()=>{ if(opts.onLeave) opts.onLeave(); else api.highlight([]); });
  if(opts.whole) tipOn(cap, ()=>opts.whole());
  return api;
}
const maxabs=(...Ms)=>Math.max(1e-9,...Ms.flatMap(M=>M.flatMap(r=>Array.from(r).map(Math.abs))));
function bars(box, vals, opts){
  opts=opts||{}; const W=opts.w||170, H=opts.h||54, n=vals.length, mx=opts.max||Math.max(1e-9,...vals), bw=W/n;
  let s=`<svg width="${W}" height="${H+14}" viewBox="0 0 ${W} ${H+14}">`;
  vals.forEach((v,i)=>{ const h=Math.max(0.5,v/mx*H), hi=opts.hi&&opts.hi(i); s+=`<rect x="${i*bw+1}" y="${H-h}" width="${bw-2}" height="${h}" rx="2" style="fill:var(${hi?'--accent':'--ink-3'});opacity:${hi?1:0.45}"><title>${v.toFixed(3)}</title></rect>`;
    if(opts.ref) { const y=H-Math.min(H,opts.ref[i]/mx*H); s+=`<line x1="${i*bw+1}" x2="${i*bw+bw-1}" y1="${y}" y2="${y}" style="stroke:var(--old);stroke-width:2"/>`; } });
  s+=`<text x="0" y="${H+12}" font-size="10" style="fill:var(--ink-3)">${opts.label||''}</text></svg>`; box.innerHTML=s;
}
function lineChart(svg, series, opts){
  while(svg.firstChild) svg.removeChild(svg.firstChild);
  const ox=48, oy=10, W=opts.W||640, H=opts.H||200, N=Math.max(2,...series.map(s=>s.v.length));
  const lo=opts.log?Math.log10(opts.min):opts.min, hi=opts.log?Math.log10(opts.max):opts.max;
  const Y=v=>{ const t=opts.log?Math.log10(Math.max(opts.min,Math.min(opts.max,v))):v; return oy+H-(t-lo)/(hi-lo)*H; };
  (opts.ticks||[]).forEach(t=>{ el('line',{x1:ox,x2:ox+W,y1:Y(t),y2:Y(t),style:'stroke:var(--rule)'},svg); el('text',{x:ox-6,y:Y(t)+4,'text-anchor':'end','font-size':11,style:'fill:var(--ink-3)'},svg,opts.fmt?opts.fmt(t):t); });
  el('text',{x:ox+W,y:oy+H+16,'text-anchor':'end','font-size':11,style:'fill:var(--ink-3)'},svg,opts.xlabel||'');
  (opts.hlines||[]).forEach(h=>{ el('line',{x1:ox,x2:ox+W,y1:Y(h.v),y2:Y(h.v),style:'stroke:var(--ink-3);stroke-dasharray:5 4'},svg); el('text',{x:ox+4,y:Y(h.v)-4,'font-size':11,style:'fill:var(--ink-3)'},svg,h.label); });
  series.forEach(s=>{ let d=''; s.v.forEach((v,i)=>{ if(!isFinite(v)) return; d+=(d?'L':'M')+(ox+i/(N-1)*W).toFixed(1)+','+Y(v).toFixed(1); });
    el('path',{d,fill:'none','stroke-width':2.2,style:`stroke:var(${s.col})${s.dash?';stroke-dasharray:6 4':''}`},svg); });
}
function setSeg(box, v){ [...box.children].forEach(b=>b.setAttribute('aria-pressed', String(b.dataset.k)===String(v))); }
function segIn(box, items, val, on){ box.innerHTML=''; items.forEach(([k,l])=>{ const b=document.createElement('button'); b.type='button'; b.textContent=l; b.dataset.k=k; b.setAttribute('aria-pressed', String(k)===String(val)); box.appendChild(b); });
  box.onclick=e=>{ const b=e.target.closest('button'); if(!b) return; [...box.children].forEach(x=>x.setAttribute('aria-pressed', x===b)); on(b.dataset.k); }; }

/* ---------------- widget 1: LoRA step by step (and every variant) ---------------- */
(function(){
  const root=$('#w-step'); if(!root) return;
  const NAMES={lora:'LoRA', rslora:'rsLoRA', dora:'DoRA', pissa:'PiSSA', loraplus:'LoRA+'};
  const cfg={kind:'lora', r:2, alpha:8, R:2, noise:0, lr:0.02}; let P, ad, mode='on', run=false, hm={}, snaps=[];
  const MAXT=600;
  const cp=M=>M.map(r=>Float64Array.from(r));
  const cpst=st=>{ const o={t:st.t}; for(const k in st) if(k!=='t') o[k]={m:cp(st[k].m), v:cp(st[k].v)}; return o; };
  function snap(){ return {A:cp(ad.A), B:cp(ad.B), m:ad.m?cp(ad.m):null, st:cpst(ad.st), e:ad.hist[ad.hist.length-1]}; }
  function stepFwd(){ const t=ad.st.t; if(t>=MAXT) return; if(snaps[t+1]){ goTo(t+1); return; } ad.step(); snaps[ad.st.t]=snap(); }
  function goTo(t){ t=Math.max(0,Math.min(t,MAXT)); while(snaps.length-1<t && !ad.dead){ goTo(snaps.length-1); ad.step(); snaps[ad.st.t]=snap(); }
    t=Math.min(t,snaps.length-1); const z=snaps[t]; ad.A=cp(z.A); ad.B=cp(z.B); if(z.m) ad.m=cp(z.m); ad.st=cpst(z.st); ad.hist=snaps.slice(0,t+1).map(q=>q.e); }
  function stop(){ run=false; $('#st-play').textContent='Train'; }
  const f=(v,d=3)=>(Math.abs(v)<5e-5&&v!==0?v.toExponential(1):v.toFixed(d));
  const mx=M=>maxabs(M);
  const K=()=>cfg.kind, plain=()=>['lora','rslora','loraplus'].includes(cfg.kind);
  const offW=()=>cfg.kind==='pissa' ? ad.base : P.W0;            // what "adapter off" leaves
  function clearHL(){ ['B','A','D','T','W0','W'].forEach(k=>hm[k]&&hm[k].highlight([])); }
  const linkTop=(i,j)=>{ ['D','T'].forEach(k=>hm[k].highlight([[i,j]])); };      // top row: the change, learned and needed
  const linkBot=(i,j)=>{ ['W0','W'].forEach(k=>hm[k].highlight([[i,j]])); };     // bottom row: the layer, before and after
  function dTip(i,j,v){
    const r=cfg.r, BA=[...Array(r)].reduce((t,_,k)=>t+ad.B[i][k]*ad.A[k][j],0), terms=[...Array(r)].map((_,k)=>`${f(ad.B[i][k])}&middot;${f(ad.A[k][j])}`).slice(0,4).join(' + ')+(r>4?' + &hellip;':'');
    let h=`<b>&Delta;W[${i+1}, ${j+1}] = ${f(v,4)}</b><br>`;
    if(plain()) h+=`= s &times; (row ${i+1} of B) &middot; (column ${j+1} of A)<br>= ${f(ad.s,2)} &times; (${terms})`;
    else if(K()==='pissa') h+=`= s&middot;(B&middot;A)[${i+1},${j+1}] &minus; its start value<br>= ${f(ad.s*BA,4)} &minus; ${f(ad.P0[i][j],4)}<br><i>PiSSA's adapter started holding ${f(ad.P0[i][j],4)} here (part of W&#8320;), so only the difference is a change.</i>`;
    else { const V=ad.Vw(), g=ad.m[0][i]/rnorm(V[i]);
      h+=`V = W&#8320; + s&middot;B&middot;A = ${f(P.W0[i][j],4)} + ${f(ad.s*BA,4)} = ${f(V[i][j],4)}<br>row ${i+1} rescaled by m/|V row| = ${f(ad.m[0][i])}/${f(rnorm(V[i]))} = ${f(g,4)}<br>W&prime; = ${f(g*V[i][j],4)}, so &Delta;W = W&prime; &minus; W&#8320; = ${f(v,4)}`; }
    return h+`<br>Needed here: <b>${f(P.D[i][j],4)}</b>. <i>Outlined in B and A: the numbers that built it.</i>`;
  }
  function reset(){
    run=false; $('#st-play').textContent='Train';
    P=problem(7, cfg.R, cfg.noise); ad=new Adapter(cfg.kind, P, cfg.r, cfg.alpha, cfg.lr, 16, 11); snaps=[snap()];
    const r=cfg.r, n=P.n, top=$('#st-mats'); top.innerHTML='';
    hm.B=heatmap(top, n, r, '', null, {
      cell:(i,k,v)=>`<b>B[${i+1}, ${k+1}] = ${f(v)}</b><br>Rule ${k+1}'s correction for output ${i+1}.<br>When rule ${k+1}'s detector (row ${k+1} of A) matches the input, output ${i+1} moves by s &times; ${f(v)} &times; the match.`
        +(ad.st.t===0 ? (K()==='pissa' ? `<br><i>PiSSA start: column ${k+1} is W&#8320;'s ${k+1}${['st','nd','rd'][k]||'th'} strongest output direction.</i>` : '<br><i>Still exactly 0: B starts at zero, so the rule writes nothing yet.</i>') : '')
        +(K()==='loraplus'?'<br>LoRA+: B learns 16&times; faster than A.':''),
      onCell:(i,k)=>{ hm.A.highlight([...Array(n)].map((_,j)=>[k,j])); hm.B.highlight([[i,k]]); }, onLeave:clearHL,
      whole:()=>`<b>B: what each rule writes</b> (${n}&times;${r})<br>Column k says how rule k changes each of the ${n} outputs. `+(K()==='pissa'?'PiSSA starts B from W&#8320;\'s strongest output directions instead of zero.':'B starts as all zeros, so a new adapter changes nothing. It is the matrix that has to grow from nothing.') });
    top.insertAdjacentHTML('beforeend','<span class="lz-op">&middot;</span>');
    hm.A=heatmap(top, r, n, '', null, {
      cell:(k,j,v)=>`<b>A[${k+1}, ${j+1}] = ${f(v)}</b><br>How much input ${j+1} counts in rule ${k+1}'s detector.<br>Row ${k+1} of A is a pattern; A&middot;x measures how strongly the input x matches it.`
        +(K()==='pissa' ? (ad.st.t===0?`<br><i>PiSSA start: W&#8320;'s ${k+1}${['st','nd','rd'][k]||'th'} strongest input direction.</i>`:'') : (ad.st.t<=1?'<br><i>Still the random start: A gets no gradient while B is zero.</i>':'')),
      onCell:(k,j)=>{ hm.B.highlight([...Array(n)].map((_,i)=>[i,k])); hm.A.highlight([[k,j]]); }, onLeave:clearHL,
      whole:()=>`<b>A: what each rule looks for</b> (${r}&times;${n})<br>Each of the ${r} rows is a pattern detector over the ${n} inputs. A turns the input into just ${r} numbers: how strongly each pattern is present. `+(K()==='pissa'?'PiSSA starts it from W&#8320;\'s strongest input directions.':'It starts random.') });
    top.insertAdjacentHTML('beforeend',`<span class="lz-op">${K()==='dora'?'&times; s, rows &times; m &rArr;':'&times; s ='}</span>`);
    hm.D=heatmap(top, n, n, '', null, { cell:dTip,
      onCell:(i,j)=>{ hm.B.highlight([...Array(r)].map((_,k)=>[i,k])); hm.A.highlight([...Array(r)].map((_,k)=>[k,j])); linkTop(i,j); }, onLeave:clearHL,
      whole:()=>({lora:`<b>&Delta;W = s&middot;B&middot;A</b>: the change, ${n}&times;${n}. Never stored while training: the layer computes B&middot;(A&middot;x). Its rank can never exceed r = ${r}.`,
        rslora:`<b>&Delta;W = s&middot;B&middot;A</b> with rsLoRA's bigger s = &alpha;/&radic;r. Same shape and rank limit as LoRA.`,
        loraplus:`<b>&Delta;W = s&middot;B&middot;A</b>, exactly as LoRA; only the optimizer differs (B learns 16&times; faster).`,
        dora:`<b>DoRA's change</b>: V = W&#8320; + s&middot;B&middot;A, then every row of V is rescaled to its learned length m. &Delta;W = W&prime; &minus; W&#8320;. The rescaling is outside B&middot;A, so this change can have rank above r.`,
        pissa:`<b>PiSSA's change</b>: s&middot;B&middot;A minus what B&middot;A held at the start. B&middot;A itself is big (it holds W&#8320;'s strongest part); only its movement is a change.`})[K()] });
    top.insertAdjacentHTML('beforeend','<span class="lz-op">&rarr;</span>');
    hm.T=heatmap(top, n, n, '', null, {
      cell:(i,j,v)=>`<b>&Delta;W*[${i+1}, ${j+1}] = ${f(v,4)}</b><br>The change the new task needs here. ${NAMES[K()]} has <b>${f(ad.delta()[i][j],4)}</b> so far.`,
      onCell:linkTop, onLeave:clearHL,
      whole:()=>`<b>&Delta;W*: the target</b><br>What W&#8320; would have to become, minus W&#8320;. In real training nobody knows it; the loss on the new data points toward it. Here it is made with rank ${cfg.R}${cfg.noise?' plus full-rank noise':''}, so you can see how close each method gets.` });
    top.querySelectorAll('.lz-op').forEach(o=>o.style.height=top.querySelector('.lz-box').style.height);
    const bot=$('#st-layer'); bot.innerHTML='';
    hm.W0=heatmap(bot, n, n, '', null, { cell:(i,j,v)=>`<b>W&#8320;[${i+1}, ${j+1}] = ${f(v)}</b><br>The trained weight.<br>`+(mode==='off'?`Adapter off: the layer uses ${f(offW()[i][j])}`+(K()==='pissa'?' (W&#8320; minus its top directions: <b>not</b> this number).':' (exactly this number).'):`The layer uses ${f(v)} + &Delta;W ${f(ad.delta()[i][j])} = <b>${f(ad.W()[i][j])}</b> (outlined on the right).`),
      onCell:linkBot, onLeave:clearHL,
      whole:()=>'<b>W&#8320;</b>: the trained layer, the &ldquo;printed book&rdquo;.'+(K()==='pissa'?' PiSSA moves its strongest part into the adapter, so the frozen part is W&#8320; minus that.':' LoRA never edits it.') });
    bot.insertAdjacentHTML('beforeend','<span class="lz-op" id="st-plus">+ &Delta;W =</span>');
    hm.W=heatmap(bot, n, n, '', null, { cell:(i,j,v)=>`<b>Entry [${i+1}, ${j+1}] = ${f(v)}</b><br>W&#8320; = ${f(P.W0[i][j])}<br>`+(mode==='off'?(K()==='pissa'?`adapter off: the residual, W&#8320; minus ${f(ad.P0[i][j])}`:'adapter off: nothing added'):`+ &Delta;W = ${f(ad.delta()[i][j])}`)+(mode==='merged'?'<br>stored once as one number':'')+'<br><i>Outlined: the same position in W&#8320;.</i>', onCell:linkBot, onLeave:clearHL,
      whole:()=> mode==='on' ? 'What the layer effectively uses with the adapter on. Never stored: the adapter\'s part is added on the fly.' : mode==='off' ? (K()==='pissa'?'Adapter off for PiSSA: the residual weight, W&#8320; minus its strongest directions. Not the original model.':'Adapter off: the layer is exactly W&#8320;.') : 'Merged: the adapted weight computed once and stored as one ordinary matrix. Same outputs as &ldquo;on&rdquo;, no extra cost at inference.' });
    bot.querySelectorAll('.lz-op').forEach(o=>o.style.height=bot.querySelector('.lz-box').style.height);
    sized=''; draw();
  }
  const ord=k=>`${k}${['st','nd','rd'][k-1]||'th'}`;
  function message(kind, md, v){
    /* kind: off | s0 | s1 | both | done | below | limit | stalled | learn */
    const r=cfg.r, k=K(), sL=cfg.alpha/r, sR=cfg.alpha/Math.sqrt(r); let h='';
    if(kind==='off') h = k==='pissa'
      ? '<b>Adapter off, PiSSA.</b> The layer now uses the residual: W&#8320; with its strongest directions taken out, because PiSSA moved them into A and B at the start. Compare the two bottom grids: they are <b>not</b> the same. This is why PiSSA gives up the off switch.'
      : '<b>Adapter off.</b> The layer ignores the adapter and uses W&#8320; alone: the bottom grid is identical to W&#8320;, to every digit. Switch it back on and the learned change returns. This is how one base model serves many tasks.';
    else if(kind==='s0') h = ({
      lora:`<b>Step 0: nothing learned yet.</b> A holds ${r} random pattern detectors. B is all zeros, so &Delta;W = s&middot;B&middot;A = 0 and the layer is exactly the trained W&#8320;. That is on purpose: a new adapter must not damage the model. Press <b>One step</b>.`,
      rslora:`<b>Step 0, rsLoRA.</b> The same start as LoRA: A random, B zero, &Delta;W = 0. The only difference is the scale: s = &alpha;/&radic;r = ${sR.toFixed(2)} instead of LoRA's &alpha;/r = ${sL.toFixed(2)}, so every step will change &Delta;W ${(sR/sL).toFixed(1)}&times; as much. Press <b>One step</b>.`,
      loraplus:`<b>Step 0, LoRA+.</b> The same start as LoRA: A random, B zero, &Delta;W = 0. The difference comes with training: B's learning rate is 16&times; A's (${(cfg.lr*16).toFixed(2)} against ${cfg.lr}). Press <b>One step</b>.`,
      dora:`<b>Step 0, DoRA.</b> As in LoRA, B = 0, so V = W&#8320; + s&middot;B&middot;A = W&#8320;. DoRA adds one more number per row, m, starting at each row's length in W&#8320; (the panel's bars). Rescaling W&#8320;'s rows to their own lengths changes nothing, so W&prime; = W&#8320;. Press <b>One step</b>.`,
      pissa:`<b>Step 0, PiSSA.</b> B and A are <b>not</b> zero: they hold W&#8320;'s ${r} strongest directions (highlighted in the panel), and exactly that part was subtracted from the frozen weight. So &Delta;W = 0 and the layer still computes W&#8320;, but the adapter now owns W&#8320;'s most important part. Press <b>One step</b>.`})[k];
    else if(kind==='s1') h = ({
      lora:`<b>Step 1: only B moved.</b> The gradient that reaches A is s&middot;B<sup>T</sup>&middot;(error), and B was zero, so A got no push. B's gradient is (error)&middot;A<sup>T</sup>, not zero, so B took its first step (largest value now ${f(v.mB)}). A faint first change appears in &Delta;W.`,
      rslora:`<b>Step 1: only B moved</b>, as in LoRA (A's gradient is multiplied by B, which was zero). But with s = ${sR.toFixed(2)} the same small step in B makes a ${(sR/sL).toFixed(1)}&times; bigger change in &Delta;W than LoRA's would.`,
      loraplus:`<b>Step 1: only B moved</b>, as in LoRA, but with a 16&times; larger learning rate, so B (largest value now ${f(v.mB)}) jumps much further in one step. A follows from step 2.`,
      dora:`<b>Step 1: B and m moved; A did not.</b> A's gradient is multiplied by B, which was zero. B took its first step, and the row lengths m took theirs too: watch the bars in the panel move off the orange marks.`,
      pissa:`<b>Step 1: A and B both moved at once.</b> B was not zero, so A gets gradient from the very first step. Both start drifting away from W&#8320;'s directions toward what the new task needs.`})[k];
    else if(kind==='both') h=`<b>Step ${v.t}: learning.</b> Each detector (a row of A) turns toward an input pattern the change needs, and each column of B learns what to write when its pattern appears. Error left: ${(100*v.e).toFixed(1)}%. Hover a cell of &Delta;W to see exactly which numbers built it.`;
    else if(kind==='done') h=`<b>Step ${v.t}: done.</b> The needed change has rank ${cfg.R} and ${NAMES[k]} has r = ${r}, enough to rebuild it: error ${(100*v.e).toFixed(2)}%. &Delta;W and &Delta;W* now look the same.`;
    else if(kind==='below') h=`<b>Step ${v.t}: below the line.</b> Error ${(100*v.e).toFixed(1)}% is under the best any rank-${r} change can do (${(100*v.best).toFixed(1)}%). That is possible because DoRA's row lengths m are not part of B&middot;A: rescaling rows changes the layer outside the rank limit. Look at the bars under &Delta;W: more than ${r} can be non-zero.`;
    else if(kind==='limit') h=`<b>Step ${v.t}: at the limit.</b> Error ${(100*v.e).toFixed(1)}% = the best any rank-${r} change can do. The needed change uses ${cfg.noise?'all 8':cfg.R} directions (orange lines), but only ${r} bar${r>1?'s':''} can grow. More training cannot help; a bigger r can. Real LoRA lives here: it keeps the strongest directions and drops the rest.`;
    else if(kind==='stalled') h = k==='pissa'
      ? `<b>Step ${v.t}: stuck above the line.</b> Error ${(100*v.e).toFixed(1)}%, while a rank-${r} change could reach ${(100*v.best).toFixed(1)}%. PiSSA's ${r} directions must keep holding W&#8320;'s strongest part <i>and</i> make the change. Here the change lies in other directions, so ${r} is not enough for both. A bigger r would fix it; so would starting from zero, like LoRA.`
      : `<b>Step ${v.t}: slowed down above the line.</b> Error ${(100*v.e).toFixed(1)}%, while a rank-${r} change could reach ${(100*v.best).toFixed(1)}%. The step size is the likely cause: try another learning rate.`;
    else h=`<b>Step ${v.t}: learning.</b> Error ${(100*v.e).toFixed(1)}% and falling. The big patterns of &Delta;W* appear first, because the strongest directions of the change give the biggest gradient. ${v.rk} of the ${r} allowed directions are in use.`;
    if(r>=8 && md!=='off') h+=`<br><span class="lz-dim">Note: on this tiny 8&times;8 matrix, r = 8 means 128 trained numbers, more than the 64 of a full &Delta;W. LoRA only saves when r is much smaller than the layer.</span>`;
    if(md==='merged') h+='<br><b>Merged:</b> the adapted weight was computed once and stored. Same output as &ldquo;on&rdquo;, and inference is one matrix product again.';
    return h;
  }
  let sized='';
  function fitBox(){
    const box=$('#st-say'), key=[box.clientWidth,cfg.kind,cfg.r,cfg.R,cfg.noise,mode].join('|');
    if(key===sized) return; sized=key;
    const keep=box.innerHTML, worst={t:600, e:0.999, mB:0.999, rk:cfg.r, best:0.999};
    box.style.minHeight='0px'; let hmax=0;
    for(const k of (mode==='off' ? ['off'] : ['s0','s1','both','done','below','limit','stalled','learn'])){ box.innerHTML=message(k, mode, worst); hmax=Math.max(hmax, box.offsetHeight); }
    box.innerHTML=keep; box.style.minHeight=hmax+'px';
  }
  function narrate(e, best, rk){
    const t=ad.st.t;
    const kind = mode==='off' ? 'off' : t===0 ? 's0' : t===1 ? 's1' : t<=12 ? 'both'
      : (best<1e-3 && e<2e-3) ? 'done' : (e<best-0.01) ? 'below' : (e<best*1.03+2e-3) ? 'limit' : (t>=300 && e>best*1.2+0.01) ? 'stalled' : 'learn';
    fitBox();
    $('#st-say').innerHTML=message(kind, mode, {t, e, mB:mx(ad.B), rk, best});
  }
  function extra(){
    const box=$('#st-extra'), k=K(), r=cfg.r;
    if(k==='lora') box.innerHTML=`<b>LoRA</b> &middot; s = &alpha;/r = ${cfg.alpha}/${r} = <b>${ad.s.toFixed(2)}</b>. The reference: every other variant changes one thing here.`;
    if(k==='rslora') box.innerHTML=`<b>rsLoRA</b> &middot; s = &alpha;/&radic;r = ${cfg.alpha}/&radic;${r} = <b>${ad.s.toFixed(2)}</b>; LoRA would use ${(cfg.alpha/r).toFixed(2)}. Same matrices, a ${(ad.s/(cfg.alpha/r)).toFixed(1)}&times; stronger change per unit of B&middot;A.`;
    if(k==='loraplus') box.innerHTML=`<b>LoRA+</b> &middot; learning rate of A = ${cfg.lr}, of B = <b>${(cfg.lr*16).toFixed(2)}</b> (16&times;). B starts at zero and has further to go, so it gets the bigger steps.`;
    if(k==='dora'){ box.innerHTML='<b>DoRA</b> &middot; the row lengths m it learns (bars) against where they started (orange). Plain LoRA has no such numbers.<div id="st-mbars"></div>';
      bars($('#st-mbars'), Array.from(ad.m[0]), {ref:ad.m0, w:300, h:46, max:Math.max(...ad.m0,...ad.m[0])*1.05, label:'one bar per output row: its length m'}); }
    if(k==='pissa'){ box.innerHTML=`<b>PiSSA</b> &middot; W&#8320;'s singular values; the ${r} highlighted ones started inside A and B. Off &rarr; the layer differs from W&#8320; by <b>${ad.offErr().toFixed(2)}</b> (LoRA: 0).<div id="st-pbars"></div>`;
      bars($('#st-pbars'), ad.Wsv, {hi:i=>i<r, w:300, h:46, label:`top ${r} of W&#8320;'s directions start the adapter`}); }
  }
  function draw(){
    const D=ad.delta(), mxW=maxabs(P.W0,P.Wt), mxD=maxabs(P.D);
    hm.B.set(ad.B, maxabs(ad.B)); hm.A.set(ad.A, maxabs(ad.A)); hm.D.set(D, mxD); hm.T.set(P.D, mxD); hm.W0.set(P.W0, mxW);
    hm.B.cap.innerHTML=`<b>B</b> (8&times;${cfg.r}) &middot; what to write<br>largest |value| ${f(mx(ad.B))}`;
    hm.A.cap.innerHTML=`<b>A</b> (${cfg.r}&times;8) &middot; what to look for<br>largest |value| ${f(mx(ad.A))}`;
    hm.D.cap.innerHTML=({dora:'<b>&Delta;W</b> &middot; DoRA: rows of W&#8320;+s&middot;B&middot;A rescaled, minus W&#8320;', pissa:'<b>&Delta;W</b> &middot; PiSSA: s&middot;B&middot;A minus its start'}[K()]||'<b>&Delta;W = s&middot;B&middot;A</b> &middot; the change so far')+'<br>same colour scale as &Delta;W*';
    hm.T.cap.innerHTML=`<b>&Delta;W*</b> &middot; the change needed`;
    hm.W0.cap.innerHTML='<b>W&#8320;</b> &middot; trained'+(K()==='pissa'?'':', frozen');
    hm.W.set(mode==='off' ? offW() : ad.W(), mxW);
    hm.W.cap.innerHTML = mode==='on' ? '<b>what the layer uses</b>: W&#8320; + &Delta;W' : mode==='off' ? (K()==='pissa'?'<b>adapter off</b>: the residual, <b>not</b> W&#8320;':'<b>adapter off</b>: exactly W&#8320;') : '<b>merged</b>: one stored matrix';
    $('#st-plus').innerHTML = mode==='off' ? '&nbsp;&nbsp;&rarr;' : '+ &Delta;W =';
    const sv=svd(D).S, rk=sv.filter(v=>v>1e-6*Math.max(1e-12,sv[0])).length;
    bars($('#st-sv'), sv, {w:300, hi:i=>i<cfg.r, ref:P.Dsv, max:Math.max(...P.Dsv,...sv), label:'directions of the change: learned (bars), needed (orange)'});
    const e=ad.err(), best=P.best(cfg.r);
    $('#st-read').innerHTML=`<b>${NAMES[K()]}</b> &middot; step <b>${ad.st.t}</b> &middot; s = <b>${ad.s.toFixed(2)}</b><br>`+
      `trained numbers: <b>${cfg.r*16+(K()==='dora'?8:0)}</b>${K()==='dora'?' (B, A and 8 lengths m)':' (B and A)'} &middot; a full &Delta;W: 64<br>`+
      `rank of &Delta;W: <b>${rk}</b>`+(K()==='dora'?' (DoRA can exceed r)':` (never more than r = ${cfg.r})`)+`<br>`+
      `error left: <b>${(100*e).toFixed(1)}%</b> &middot; best any rank-${cfg.r} change can do: <b>${(100*best).toFixed(1)}%</b>`;
    extra(); narrate(e, best, rk);
    $('#st-t').value=ad.st.t; $('#st-tv').textContent=ad.st.t; $('#st-back').disabled=ad.st.t===0; $('#st-step').disabled=ad.st.t>=MAXT;
    lineChart($('#st-curve'), [{v:ad.hist,col:'--accent'}], {min:1e-4,max:1.5,log:true,ticks:[1,0.1,0.01,0.001,1e-4],fmt:t=>(100*t)+'%',xlabel:'training step',hlines:[{v:Math.max(1e-4,best),label:`best any rank-${cfg.r} change can do`}],W:640,H:150});
  }
  tipOn($('#st-sv'), ()=>'<b>The directions of the change</b><br>Every matrix can be split into independent directions (its singular values, largest first). Bars: how strongly the learned &Delta;W acts in each direction. Orange lines: how strongly the needed &Delta;W* does. With LoRA only the first r bars can ever grow: that is the rank limit.');
  tipOn($('#st-curve'), ()=>'<b>Error left after each step</b>, on a log scale: 100% = nothing learned, 0% = the change is rebuilt exactly. The dashed line is the best any rank-r change can do (Eckart&ndash;Young, chapter 7). LoRA cannot go below it; DoRA can, because its row lengths sit outside B&middot;A.');
  function loop(){ if(!run) return; for(let k=0;k<4;k++) stepFwd(); draw(); if(ad.st.t>=MAXT||ad.dead){ stop(); return; } requestAnimationFrame(loop); }
  segIn($('#st-kind'), Object.entries(NAMES), cfg.kind, k=>{ cfg.kind=k; reset(); });
  segIn($('#st-r'), [1,2,3,4,8].map(v=>[v,'r = '+v]), cfg.r, k=>{ cfg.r=+k; reset(); });
  segIn($('#st-need'), [1,2,4,8].map(v=>[v,'needed rank '+v]), cfg.R, k=>{ cfg.R=+k; reset(); });
  segIn($('#st-noise'), [[0,'no noise'],[1,'+ full-rank noise']], cfg.noise, k=>{ cfg.noise=+k; reset(); });
  segIn($('#st-mode'), [['on','adapter on'],['off','adapter off'],['merged','merged']], mode, k=>{ mode=k; draw(); });
  $('#st-play').onclick=()=>{ if(ad.st.t>=MAXT) goTo(0); run=!run; $('#st-play').textContent=run?'Pause':'Train'; if(run) loop(); };
  $('#st-step').onclick=()=>{ stop(); stepFwd(); draw(); };
  $('#st-back').onclick=()=>{ stop(); goTo(ad.st.t-1); draw(); };
  $('#st-t').addEventListener('input', e=>{ stop(); goTo(+e.target.value); draw(); });
  $('#st-reset').onclick=reset;
  reset();
  try { new ResizeObserver(()=>{ fitBox(); }).observe($('#st-say')); } catch(e) { addEventListener('resize', fitBox); }
  (window.LZ=window.LZ||{}).step=c=>{ cfg.kind=c.kind||'lora'; cfg.r=c.r; cfg.R=c.need; cfg.noise=c.noise; mode=c.mode||'on';
    setSeg($('#st-kind'),cfg.kind); setSeg($('#st-r'),c.r); setSeg($('#st-need'),c.need); setSeg($('#st-noise'),c.noise); setSeg($('#st-mode'),mode); reset();
    if(c.train){ run=true; $('#st-play').textContent='Pause'; loop(); } };
})();

/* ---------------- widget 2: five variants, one problem ---------------- */
(function(){
  const root=$('#w-race'); if(!root) return;
  const KINDS=[['lora','LoRA','--accent','s = &alpha;/r. B starts at 0.'],['rslora','rsLoRA','--new','s = &alpha;/&radic;r: a bigger step at the same learning rate.'],
               ['dora','DoRA','--old','Length m per row, direction from W&#8320;+sBA.'],['pissa','PiSSA','--warn','A, B start as W&#8320;\'s top-r singular directions.'],
               ['loraplus','LoRA+','--ink-2','B learns 16&times; faster than A.']];
  const EXPLAIN={
    lora:'<div class="lz-tt">LoRA &middot; the reference</div><div class="lz-tr"><span>How</span><span>W&prime; = W&#8320; + s&middot;B&middot;A, s = &alpha;/r. A starts random, B at zero, so training starts from the exact trained model.</span></div><div class="lz-tr"><span>Different</span><span>Nothing: this is the baseline the other four change one thing in.</span></div><div class="lz-tr"><span>Costs</span><span>r&middot;(out + in) trained numbers per layer; zero extra cost after merging.</span></div><div class="lz-tr"><span>Helps when</span><span>Almost always the right first try.</span></div><div class="lz-tr"><span>Measured here</span><span>Ends exactly on the dashed line: the best a rank-r change can do (chapter 7).</span></div>',
    rslora:'<div class="lz-tt">rsLoRA &middot; a different scale</div><div class="lz-tr"><span>How</span><span>The same matrices as LoRA, but s = &alpha;/&radic;r instead of &alpha;/r.</span></div><div class="lz-tr"><span>Different</span><span>Only the scale. At r = 4 the change is applied 2&times; as strongly, at r = 64 8&times;. With plain LoRA a large r makes each direction&rsquo;s effect tiny, so large ranks learn slowly; rsLoRA fixes that.</span></div><div class="lz-tr"><span>Costs</span><span>Nothing extra. But bigger steps: it may need a smaller learning rate.</span></div><div class="lz-tr"><span>Helps when</span><span>You use a large rank (64 and up).</span></div><div class="lz-tr"><span>Measured here</span><span>On the real hybrid at r = 64 it diverged at plain LoRA&rsquo;s best learning rate, and gave no gain with a matched one (chapter 17).</span></div>',
    dora:'<div class="lz-tt">DoRA &middot; length and direction apart</div><div class="lz-tr"><span>How</span><span>Each output row of the weight = a length m (one trainable number per row) &times; a direction, taken from W&#8320; + s&middot;B&middot;A and normalized.</span></div><div class="lz-tr"><span>Different</span><span>Plain LoRA can only add B&middot;A, so changing a row&rsquo;s length also turns it. DoRA can stretch a row without turning it, or turn it without stretching it.</span></div><div class="lz-tr"><span>Costs</span><span>Plus one number per output row; a little more compute per step (a norm per row).</span></div><div class="lz-tr"><span>Helps when</span><span>The task needs rows to grow or shrink, which full fine-tuning often does.</span></div><div class="lz-tr"><span>Measured here</span><span>Goes below the dashed line in this widget, because m is outside the rank limit; within a point of LoRA on the three real models.</span></div>',
    pissa:'<div class="lz-tt">PiSSA &middot; a different start</div><div class="lz-tr"><span>How</span><span>A and B start as the r strongest singular directions of W&#8320;, and those are subtracted from the frozen weight. The output starts unchanged.</span></div><div class="lz-tr"><span>Different</span><span>LoRA starts the change at zero; PiSSA starts the adapter <i>holding</i> W&#8320;&rsquo;s most important part, so training moves that part first.</span></div><div class="lz-tr"><span>Costs</span><span>One SVD per layer at the start. And the off switch breaks: off gives W&#8320; minus its top directions.</span></div><div class="lz-tr"><span>Helps when</span><span>The new task mainly adjusts what the weight already does most strongly.</span></div><div class="lz-tr"><span>Measured here</span><span>Stalls in this widget (the needed change lies elsewhere); within a point of LoRA on the hybrid; off no longer gives back the model.</span></div>',
    loraplus:'<div class="lz-tt">LoRA+ &middot; two learning rates</div><div class="lz-tr"><span>How</span><span>Plain LoRA, but B is trained with a learning rate 16&times; that of A.</span></div><div class="lz-tr"><span>Different</span><span>Only the optimizer. B starts at zero and must travel furthest, so it gets bigger steps.</span></div><div class="lz-tr"><span>Costs</span><span>Nothing extra. One more setting (the ratio) to get right.</span></div><div class="lz-tr"><span>Helps when</span><span>Wide layers and a learning rate tuned for it: the paper reports faster training.</span></div><div class="lz-tr"><span>Measured here</span><span>Fastest start in this widget; overshoots at lr 0.1; on the real hybrid it diverged at plain LoRA&rsquo;s best rate and was within noise at a matched one.</span></div>',
  };
  const cfg={r:4, alpha:8, lr:0.01, R:4, noise:1}; let P, ads, run=false, cards={};
  function reset(){
    run=false; $('#rc-play').textContent='Train all five';
    P=problem(21, cfg.R, cfg.noise);
    ads=KINDS.map(([k],i)=>new Adapter(k, P, cfg.r, cfg.alpha, cfg.lr, 16, 33));
    const box=$('#rc-cards'); box.innerHTML='';
    KINDS.forEach(([k,name,col,how],i)=>{
      const c=document.createElement('div'); c.className='lz-card k-'+k; c.style.borderTopColor=`var(${col})`;
      c.innerHTML=`<div class="lz-ct" style="color:var(${col})">${name}<button type="button" class="lz-info" aria-label="How ${name} differs from the others">i</button></div><div class="lz-cs">${how}</div><div class="lz-hmbox"></div><div class="lz-extra"></div><div class="lz-stat"></div>`;
      box.appendChild(c);
      const ad=ads[i];
      cards[k]={c, hm:heatmap(c.querySelector('.lz-hmbox'), P.n, P.n, 'learned change W&prime; &minus; W&#8320;', 13,
        {cell:(r,j,v)=>`<b>${name}: change at [${r+1}, ${j+1}] = ${v.toFixed(4)}</b><br>needed: ${P.D[r][j].toFixed(4)}`}), extra:c.querySelector('.lz-extra'), stat:c.querySelector('.lz-stat')};
      const go=document.createElement('button'); go.type='button'; go.className='lz-trybtn lz-go'; go.textContent='step by step \u25B8';
      go.title=`Open ${name} in the step-by-step widget above`; c.appendChild(go);
      go.addEventListener('click',()=>{ if(!window.LZ||!window.LZ.step) return; window.LZ.step({kind:k, r:Math.min(cfg.r,8), need:cfg.R===8?4:cfg.R, noise:cfg.noise});
        $('#w-step').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth', block:'start'}); });
      const info=c.querySelector('.lz-info');
      tipOn(c.querySelector('.lz-ct'), ()=>EXPLAIN[k]);
      const pin=()=>{ const r=info.getBoundingClientRect(); showTip({clientX:r.right, clientY:r.bottom}, EXPLAIN[k], root); };
      info.addEventListener('click', e=>{ e.stopPropagation(); TIP.style.display==='block' && TIP.dataset.k===k ? hideTip() : (pin(), TIP.dataset.k=k); });
      info.addEventListener('focus', pin); info.addEventListener('blur', hideTip);
    });
    draw();
  }
  function draw(){
    const mxD=maxabs(P.D);
    ads.forEach(ad=>{ const C=cards[ad.kind]; C.hm.set(ad.delta(), mxD);
      const e=ad.hist[ad.hist.length-1];
      C.stat.innerHTML = ad.dead ? '<b class="o">diverged</b>: the step was too big' :
        `error <b>${(100*e).toFixed(1)}%</b>`+(ad.kind==='pissa'?`<br>off &rarr; W&#8320; changed by <b>${ad.offErr().toFixed(2)}</b>`:'<br>off &rarr; exactly W&#8320;');
      if(ad.kind==='lora') C.extra.innerHTML=`s = ${cfg.alpha}/${cfg.r} = <b>${ad.s.toFixed(2)}</b>`;
      if(ad.kind==='rslora') C.extra.innerHTML=`s = ${cfg.alpha}/&radic;${cfg.r} = <b>${ad.s.toFixed(2)}</b> (${(ad.s/(cfg.alpha/cfg.r)).toFixed(1)}&times; LoRA's)`;
      if(ad.kind==='loraplus') C.extra.innerHTML=`lr A = ${cfg.lr}, lr B = <b>${(cfg.lr*16).toFixed(2)}</b>`;
      if(ad.kind==='dora') bars(C.extra, Array.from(ad.m[0]), {ref:ad.m0, w:150, h:40, max:Math.max(...ad.m0,...ad.m[0])*1.05, label:'row lengths m: learned vs start'});
      if(ad.kind==='pissa') bars(C.extra, ad.Wsv, {hi:i=>i<cfg.r, w:150, h:40, label:`W&#8320;'s directions: top ${cfg.r} start A, B`});
    });
    lineChart($('#rc-curve'), ads.map((ad,i)=>({v:ad.hist, col:KINDS[i][2]})),
      {min:1e-3,max:2,log:true,ticks:[1,0.1,0.01,0.001],fmt:t=>(100*t)+'%',xlabel:'training step (error left, log scale)',
       hlines:[{v:Math.max(1e-3,P.best(cfg.r)),label:`best any rank-${cfg.r} additive change can do`}],W:640,H:190});
  }
  function loop(){ if(!run) return; for(let k=0;k<3;k++) ads.forEach(a=>a.step()); draw();
    if(ads[0].st.t>=400){ run=false; $('#rc-play').textContent='Train all five'; return; } requestAnimationFrame(loop); }
  segIn($('#rc-r'), [1,2,4,8].map(v=>[v,'r = '+v]), cfg.r, k=>{ cfg.r=+k; reset(); });
  segIn($('#rc-lr'), [0.003,0.01,0.03,0.1].map(v=>[v,'lr '+v]), cfg.lr, k=>{ cfg.lr=+k; reset(); });
  segIn($('#rc-alpha'), [2,8,32].map(v=>[v,'α = '+v]), cfg.alpha, k=>{ cfg.alpha=+k; reset(); });
  segIn($('#rc-need'), [[1,'needed rank 1'],[4,'needed rank 4'],[8,'needed rank 8']], cfg.R, k=>{ cfg.R=+k; reset(); });
  segIn($('#rc-noise'), [[0,'clean'],[1,'+ noise']], cfg.noise, k=>{ cfg.noise=+k; reset(); });
  $('#rc-play').onclick=()=>{ run=!run; $('#rc-play').textContent=run?'Pause':'Train all five'; if(run) loop(); };
  $('#rc-reset').onclick=reset;
  reset();
  (window.LZ=window.LZ||{}).race=c=>{ cfg.r=c.r; cfg.alpha=c.alpha; cfg.lr=c.lr; cfg.R=c.need; cfg.noise=c.noise;
    setSeg($('#rc-r'),c.r); setSeg($('#rc-alpha'),c.alpha); setSeg($('#rc-lr'),c.lr); setSeg($('#rc-need'),c.need); setSeg($('#rc-noise'),c.noise); reset();
    if(c.train){ run=true; $('#rc-play').textContent='Pause'; loop(); } };
})();

/* ---------------- widget 3: the scale s for LoRA and rsLoRA ---------------- */
(function(){
  const svg=$('#sc-svg'); if(!svg) return; let alpha=16;
  const rs=[1,2,4,8,16,32,64,128,256];
  function draw(){
    while(svg.firstChild) svg.removeChild(svg.firstChild);
    const ox=48, oy=10, W=640, H=190, lx=r=>ox+Math.log2(r)/8*W, mx=alpha, Y=v=>oy+H-Math.log2(v/ (alpha/256))/Math.log2(256)*H;
    [alpha, alpha/4, alpha/16, alpha/64, alpha/256].forEach(t=>{ el('line',{x1:ox,x2:ox+W,y1:Y(t),y2:Y(t),style:'stroke:var(--rule)'},svg); el('text',{x:ox-6,y:Y(t)+4,'text-anchor':'end','font-size':11,style:'fill:var(--ink-3)'},svg,+t.toPrecision(3)); });
    rs.forEach(r=>el('text',{x:lx(r),y:oy+H+16,'text-anchor':'middle','font-size':11,style:'fill:var(--ink-3)'},svg,r));
    el('text',{x:ox+W,y:oy+H+32,'text-anchor':'end','font-size':11,style:'fill:var(--ink-3)'},svg,'rank r');
    [['--accent',r=>alpha/r,'LoRA: s = α/r'],['--new',r=>alpha/Math.sqrt(r),'rsLoRA: s = α/√r']].forEach(([c,f,l],i)=>{
      el('path',{d:rs.map((r,j)=>(j?'L':'M')+lx(r)+','+Y(f(r))).join(''),fill:'none','stroke-width':2.5,style:`stroke:var(${c})`},svg);
      el('text',{x:ox+W-4,y:Y(f(256))+(i?-8:16),'text-anchor':'end','font-size':12,'font-weight':600,style:`fill:var(${c})`},svg,l); });
    $('#sc-read').innerHTML=`at r = 8: LoRA s = <b>${(alpha/8).toFixed(2)}</b>, rsLoRA s = <b>${(alpha/Math.sqrt(8)).toFixed(2)}</b><br>at r = 64: LoRA s = <b>${(alpha/64).toFixed(3)}</b>, rsLoRA s = <b>${(alpha/8).toFixed(2)}</b> (8&times; bigger)<br>A bigger s means a bigger change per update, so rsLoRA at large r needs a smaller learning rate (chapter 17 measured both diverging at plain LoRA's best rate).`;
  }
  $('#sc-a').oninput=e=>{ alpha=+e.target.value; $('#sc-av').textContent=alpha; draw(); };
  draw();
})();

/* ---------------- widget 4: the measured trade-off, every run ---------------- */
(function(){
  const svg=$('#to-svg'); if(!svg || !DATA.tradeoff) return; let model='Hybrid';
  function draw(){
    while(svg.firstChild) svg.removeChild(svg.firstChild);
    const d=DATA.tradeoff[model], pts=d.points, ox=60, oy=12, W=600, H=240;
    const xs=pts.map(p=>p.new), ys=pts.map(p=>p.old).concat([d.base_old]);
    const xr=[Math.min(...xs),Math.max(...xs)], yr=[Math.min(...ys),Math.max(...ys)];
    const pad=(a)=>[a[0]-(a[1]-a[0])*0.08, a[1]+(a[1]-a[0])*0.08];
    let [x0,x1]=pad(xr), [y0,y1]=pad(yr); if(d.pct){ x0=Math.max(0,x0); y0=Math.max(0,y0); }
    const X=v=>ox+(d.new_lower?(x1-v):(v-x0))/(x1-x0)*W, Y=v=>oy+H-(d.old_lower?(y1-v):(v-y0))/(y1-y0)*H;
    for(let k=0;k<=4;k++){ const vy=y0+(y1-y0)*k/4, vx=x0+(x1-x0)*k/4;
      el('line',{x1:ox,x2:ox+W,y1:Y(vy),y2:Y(vy),style:'stroke:var(--rule)'},svg); el('text',{x:ox-6,y:Y(vy)+4,'text-anchor':'end','font-size':11,style:'fill:var(--ink-3)'},svg,d.fmt(vy));
      el('text',{x:X(vx),y:oy+H+16,'text-anchor':'middle','font-size':11,style:'fill:var(--ink-3)'},svg,d.fmt(vx)); }
    el('line',{x1:ox,x2:ox+W,y1:Y(d.base_old),y2:Y(d.base_old),style:'stroke:var(--ink-3);stroke-dasharray:5 4'},svg);
    el('text',{x:ox+W-4,y:Y(d.base_old)-5,'text-anchor':'end','font-size':11,style:'fill:var(--ink-3)'},svg,'old task before fine-tuning = every adapter switched off');
    el('text',{x:ox+W,y:oy+H+32,'text-anchor':'end','font-size':11,style:'fill:var(--ink-3)'},svg,'new task: '+d.new_label+' → better');
    el('text',{transform:`translate(13,${oy+H/2}) rotate(-90)`,'text-anchor':'middle','font-size':11,style:'fill:var(--ink-3)'},svg,'old task: '+d.old_label+' → better');
    pts.forEach(p=>{ const col=p.kind==='full'?'--warn':p.kind==='bn'?'--old':p.kind==='probe'?'--ink-3':'--accent';
      const c=el('circle',{cx:X(p.new),cy:Y(p.old),r:p.kind==='full'?8:6,style:`fill:var(${col});opacity:.85;cursor:pointer`},svg);
      el('title',{},c,`${p.name}\nnew task: ${d.fmt(p.new)}\nold task, adapter on: ${d.fmt(p.old)}`);
      c.addEventListener('mouseenter',()=>{ $('#to-read').innerHTML=`<b>${p.name}</b><br>new task ${d.new_label}: <b>${d.fmt(p.new)}</b><br>old task (${d.old_label}), adapter on: <b>${d.fmt(p.old)}</b>`+(p.kind==='full'?'<br>no off switch: the old model is gone':'<br>switched off: back to '+d.fmt(d.base_old)); });
      if(p.kind==='full') el('text',{x:X(p.new)+11,y:Y(p.old)+4,'font-size':11,'font-weight':600,style:'fill:var(--warn)'},svg,'full fine-tune');
    });
  }
  segIn($('#to-model'), Object.keys(DATA.tradeoff).map(k=>[k,k]), model, k=>{ model=k; draw(); });
  ['LLM','ViT','Hybrid'].forEach(k=>{ const t=DATA.tradeoff[k]; if(t) t.fmt = t.pct ? (v=>(100*v).toFixed(1)+'%') : (v=>v.toFixed(2)); });
  draw();
})();

/* ---------------- the formula: hover a symbol ---------------- */
(function(){
  const T={
    dw:'<b>&Delta;W</b>, &ldquo;delta W&rdquo;: the <i>change</i> to the weight that the new task needs. The layer becomes (W + &Delta;W)&middot;x. LoRA never stores it whole; it builds it from B and A.',
    s:'<b>s = &alpha; / r</b>: the scale. B&middot;A is multiplied by it, so the change keeps roughly the same size when you change r, and you do not have to re-tune the learning rate. &alpha; is a fixed number you pick (often 16).',
    B:'<b>B</b>, out &times; r: the &ldquo;up&rdquo; matrix. It takes the r numbers from A and spreads them back to all out outputs: <i>what each rule writes</i>. It starts at zero, so a new adapter changes nothing.',
    A:'<b>A</b>, r &times; in: the &ldquo;down&rdquo; matrix. It squeezes the in inputs into just r numbers: <i>what each rule looks for</i>. It starts random.',
    r:'<b>r &laquo; min(out, in)</b>: &ldquo;r is much smaller than both sizes of the layer&rdquo;. r is the rank, the number of rules. Because r is small, B and A together have r&middot;(out + in) numbers instead of out&middot;in: 6,144 instead of 147,456 for a 384&times;384 layer with r = 8.'};
  document.querySelectorAll('.lz-sym').forEach(el=>{
    tipOn(el, ()=>T[el.dataset.sym]);
    el.addEventListener('mouseenter',()=>document.querySelectorAll(`.lz-sym[data-sym="${el.dataset.sym}"]`).forEach(x=>x.classList.add('on')));
    el.addEventListener('mouseleave',()=>document.querySelectorAll('.lz-sym.on').forEach(x=>x.classList.remove('on')));
  });
})();

/* ---------------- "Try this": hover shows where to look, the button sets it up ---------------- */
(function(){
  document.querySelectorAll('li.lz-try').forEach(li=>{
    const cfg=JSON.parse(li.dataset.cfg), sel=li.dataset.hl, w=li.dataset.w;
    const b=document.createElement('button'); b.type='button'; b.className='lz-trybtn'; b.textContent='Set it up ▶'; li.appendChild(b);
    const targets=()=>[...document.querySelectorAll(sel)];
    li.addEventListener('mouseenter',()=>targets().forEach(t=>t.classList.add('lz-glow')));
    li.addEventListener('mouseleave',()=>targets().forEach(t=>t.classList.remove('lz-glow')));
    b.addEventListener('click',()=>{ if(!window.LZ||!window.LZ[w]) return; window.LZ[w](cfg);
      const box=document.getElementById(w==='step'?'w-step':'w-race'); box.scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth', block:'start'});
      setTimeout(()=>targets().forEach(t=>{ t.classList.add('lz-glow'); setTimeout(()=>t.classList.remove('lz-glow'),2500); }),300); });
  });
})();

/* ---------------- what rank looks like: any matrix, or each variant learning a change in 2D ---------------- */
(function(){
  const svg=$('#rk-svg'); if(!svg) return;
  const N=36, psi=20*Math.PI/180, NAMES={lora:'LoRA', rslora:'rsLoRA', dora:'DoRA', pissa:'PiSSA', loraplus:'LoRA+'};
  const st={s1:1.2, s2:0.6, th:30, kind:'matrix', t:0, r:1, off:false};
  const f=v=>v.toFixed(2);
  function W0(){ const t=st.th*Math.PI/180, c=Math.cos(t), s=Math.sin(t), cp=Math.cos(-psi), sp=Math.sin(-psi);
    const U=[[c,-s],[s,c]], V=[[cp,-sp],[sp,cp]];   /* M = R(theta) diag(s1, s2) R(-psi) */
    return mat(2,2,(i,j)=>U[i][0]*st.s1*V[0][j]+U[i][1]*st.s2*V[1][j]); }
  function target(){ /* the change the "new task" needs: a rank-1 push, 0.55 * b a^T */
    const b=[Math.cos(115*Math.PI/180), Math.sin(115*Math.PI/180)], a=[Math.cos(10*Math.PI/180), Math.sin(10*Math.PI/180)];
    return mat(2,2,(i,j)=>0.55*b[i]*a[j]); }
  let cache={key:'', ad:null};
  function trained(){
    const key=[st.kind,st.s1,st.s2,st.th,st.r].join('|');
    if(cache.key!==key || cache.ad.st.t>st.t){ const Wz=W0(), D=target(), S=svd(D).S, tot=S.reduce((t,v)=>t+v*v,0);
      const P={n:2, W0:Wz, D, Wt:madd(Wz,D), Dsv:S, best:r=>S.slice(r).reduce((t,v)=>t+v*v,0)/tot};
      cache={key, ad:new Adapter(st.kind, P, st.r, 1, 0.03, 16, 5)}; }
    while(cache.ad.st.t<st.t && !cache.ad.dead) cache.ad.step();
    return cache.ad;
  }
  let hot=-1;
  const pts=[...Array(N)].map((_,k)=>{ const a=2*Math.PI*k/N; return [Math.cos(a),Math.sin(a)]; });
  const ap=(M,x)=>[M[0][0]*x[0]+M[0][1]*x[1], M[1][0]*x[0]+M[1][1]*x[1]];
  function axes(o,lab){ el('line',{x1:o.x-140,x2:o.x+140,y1:o.y,y2:o.y,style:'stroke:var(--rule)'},svg); el('line',{x1:o.x,x2:o.x,y1:o.y-140,y2:o.y+140,style:'stroke:var(--rule)'},svg);
    el('text',{x:o.x,y:o.y-128,'text-anchor':'middle','font-size':12,'font-weight':600,style:'fill:var(--ink-2)'},svg,lab); }
  function inputs(L,sc){ pts.forEach((x,k)=>{ const p1=el('circle',{cx:L.x+x[0]*sc,cy:L.y-x[1]*sc,r:k===hot?7:4.5,style:`fill:hsl(${Math.round(360*k/N)} 70% 55%);cursor:pointer`},svg);
    p1.addEventListener('mouseenter',()=>{ hot=k; draw(); }); }); }
  function draw(){
    while(svg.firstChild) svg.removeChild(svg.firstChild);
    $('#rk-s1v').textContent=f(st.s1); $('#rk-s2v').textContent=f(st.s2); $('#rk-thv').innerHTML=st.th+'&deg;';
    $('#rk-vctrl').style.display = st.kind==='matrix' ? 'none' : '';
    $('#rk-pre').parentElement.style.display = st.kind==='matrix' ? '' : 'none';
    $('#rk-offwrap').style.display = st.kind==='pissa' ? '' : 'none';
    $('#rk-tv').textContent=st.t;
    const sc=80, L={x:170,y:150}, R={x:520,y:150};
    if(st.kind==='matrix') return drawMatrix(sc,L,R);
    const ad=trained(), Wz=W0(), Wn = (st.kind==='pissa' && st.off) ? ad.base : ad.W(), Wt=madd(Wz,target());
    axes(L,'inputs x'); axes(R, st.kind==='pissa'&&st.off ? 'outputs, adapter off' : 'outputs: W₀x (grey) → W′x');
    el('text',{x:345,y:156,'text-anchor':'middle','font-size':22,style:'fill:var(--ink-3)'},svg,'→');
    pts.forEach((x,k)=>{ const y0=ap(Wz,x), yt=ap(Wt,x), y1=ap(Wn,x), col=`hsl(${Math.round(360*k/N)} 70% 55%)`, big=k===hot;
      el('circle',{cx:R.x+y0[0]*sc,cy:R.y-y0[1]*sc,r:2.5,style:'fill:var(--ink-3);opacity:.6'},svg);
      el('circle',{cx:R.x+yt[0]*sc,cy:R.y-yt[1]*sc,r:big?7:5,style:`fill:none;stroke:${col};stroke-width:1.2;opacity:.55`},svg);
      el('line',{x1:R.x+y0[0]*sc,y1:R.y-y0[1]*sc,x2:R.x+y1[0]*sc,y2:R.y-y1[1]*sc,'stroke-width':big?2.5:1.2,style:`stroke:${col};opacity:.85`},svg);
      el('circle',{cx:R.x+y1[0]*sc,cy:R.y-y1[1]*sc,r:big?6:3.8,style:`fill:${col}`},svg); });
    inputs(L,sc);
    const D=madd(Wn,Wz,-1), sv=svd(D).S, rk = sv[0]<1e-6 ? 0 : (sv[1]/sv[0]<2e-3 ? 1 : 2), e=fro2(madd(Wn,Wt,-1))/fro2(target());
    const arrows = rk===0 ? 'no point has moved' : rk===1 ? '<b>all arrows are parallel</b>: every output moved along one direction (rank 1)' : '<b>the arrows point in different directions</b>: this change is not rank 1';
    const intro=({
      lora:()=>`<b>LoRA, r = ${st.r}.</b> &Delta;W = s&middot;B&middot;A with s = 1/${st.r}. Every grey dot (W&#8320;x) is pushed by &Delta;W&middot;x = (A&middot;x)&middot;s&middot;B: the input only decides <i>how far</i>, B decides <i>which way</i>. With r = 1 that is one direction for every point.`,
      rslora:()=>`<b>rsLoRA, r = ${st.r}.</b> The same as LoRA with s = 1/&radic;${st.r} = ${f(ad.s)} instead of 1/${st.r} = ${f(1/st.r)}. `+(st.r===1?'At r = 1 the two scales are equal, so this is LoRA exactly: compare the two buttons. Choose r = 2 to see the difference.':'At r = 2 rsLoRA takes bigger steps: drag the step slider and compare with LoRA at r = 2.'),
      dora:()=>`<b>DoRA, r = ${st.r}.</b> V = W&#8320; + s&middot;B&middot;A, then each row of V is rescaled to its own learned length m (now ${f(ad.m[0][0])}, ${f(ad.m[0][1])}; at the start ${f(ad.m0[0])}, ${f(ad.m0[1])}). Because the two rows are scaled by different numbers, the arrows need not be parallel even with r = 1.`,
      pissa:()=>`<b>PiSSA, r = ${st.r}.</b> A and B started as W&#8320;'s strongest direction, and that part was taken out of the frozen weight. Tick <i>adapter off</i>: the outputs collapse onto a line, because W&#8320; without its strongest direction is rank ${2-st.r}. With LoRA, off would give back the grey ellipse. Note the arrows: PiSSA's change is s&middot;B&middot;A minus its starting value, the difference of two rank-1 matrices, so even at r = 1 it need not be parallel.`,
      loraplus:()=>`<b>LoRA+, r = ${st.r}.</b> Exactly LoRA's formula; only B learns 16&times; faster (learning rate ${(0.03*16).toFixed(2)} against 0.03). Drag the step slider slowly and compare with LoRA: at step 5 LoRA+ is already much closer, but its big steps on B overshoot, and around step 15 plain LoRA is ahead. Both settle on the target.`})[st.kind]();
    $('#rk-read').innerHTML=`${intro}<br>Step <b>${st.t}</b>: ${st.kind==='pissa'&&st.off?'adapter off, the layer is the residual W&#8320; &minus; (its strongest part)':arrows}. Distance from the target outlines: <b>${(100*e).toFixed(1)}%</b>.<br><span class="lz-dim">Grey dots: W&#8320;x, the trained layer. Hollow circles: where the new task wants each output. Lines: how far the adapter has moved each point. Hover a point on the left to follow it.</span>`;
  }
  function drawMatrix(sc,L,R){
    const m=W0();
    axes(L,'inputs x'); axes(R,'outputs M·x');
    el('text',{x:345,y:156,'text-anchor':'middle','font-size':22,style:'fill:var(--ink-3)'},svg,'→');
    const t=st.th*Math.PI/180, u1=[Math.cos(t),Math.sin(t)], u2=[-Math.sin(t),Math.cos(t)];
    [[u1,st.s1,'--accent','direction 1'],[u2,st.s2,'--new','direction 2']].forEach(([u,s,col,lab])=>{
      if(s<0.005) return; const x2=R.x+u[0]*s*sc, y2=R.y-u[1]*s*sc;
      el('line',{x1:R.x,y1:R.y,x2,y2,'stroke-width':3,style:`stroke:var(${col})`},svg);
      el('line',{x1:R.x,y1:R.y,x2:R.x-u[0]*s*sc,y2:R.y+u[1]*s*sc,'stroke-width':1,style:`stroke:var(${col});stroke-dasharray:3 3`},svg);
      el('text',{x:x2+6*Math.sign(u[0]||1),y:y2-6,'font-size':11,'text-anchor':u[0]<0?'end':'start',style:`fill:var(${col})`},svg,lab); });
    pts.forEach((x,k)=>{ const y=ap(m,x), col=`hsl(${Math.round(360*k/N)} 70% 55%)`, big=k===hot;
      el('circle',{cx:R.x+y[0]*sc,cy:R.y-y[1]*sc,r:big?7:4.5,style:`fill:${col};opacity:.9`},svg);
      if(big) el('line',{x1:R.x,y1:R.y,x2:R.x+y[0]*sc,y2:R.y-y[1]*sc,'stroke-width':1.5,style:'stroke:var(--ink-2)'},svg); });
    inputs(L,sc);
    const r=(st.s1>0.005)+(st.s2>0.005);
    const what = r===2 ? `<b>rank 2</b>: the outputs fill an ellipse that covers the plane: the matrix can push outputs in <i>any</i> direction, by mixing its two independent directions.`
      : r===1 ? `<b>rank 1</b>: every output lies on <b>one line</b>, whatever the input. Opposite inputs land on top of each other. Only one direction is left: the one-knob mixing desk. This is what a rank-1 LoRA change does to a layer.`
      : `<b>rank 0</b>: every input goes to zero. The matrix changes nothing, like a new LoRA adapter whose B is still zero.`;
    const nearly = (r===2 && Math.min(st.s1,st.s2)/Math.max(st.s1,st.s2)<0.15) ? '<br>Almost rank 1: the second direction is so weak that a rank-1 matrix would capture nearly all of it. Real fine-tuning changes look like this (chapter 11): a few strong directions and many weak ones.' : '';
    $('#rk-read').innerHTML=`M = [[${f(m[0][0])}, ${f(m[0][1])}], [${f(m[1][0])}, ${f(m[1][1])}]] &middot; singular values (strength of each direction): <b>${f(st.s1)}</b>, <b>${f(st.s2)}</b><br>${what}${nearly}<br><span class="lz-dim">Hover a point on the left to follow it to its output.</span>`;
  }
  let run=false;
  function loop(){ if(!run) return; st.t=Math.min(150, st.t+1); $('#rk-t').value=st.t; draw(); if(st.t>=150){ run=false; $('#rk-play').textContent='Train'; return; } requestAnimationFrame(loop); }
  [['rk-s1','s1'],['rk-s2','s2'],['rk-th','th']].forEach(([id,k])=>$('#'+id).addEventListener('input',e=>{ st[k]=+e.target.value; setSeg($('#rk-pre'),''); draw(); }));
  segIn($('#rk-pre'), [['r2','rank 2'],['near','almost rank 1'],['r1','rank 1'],['r0','rank 0']], 'r2', k=>{
    Object.assign(st, {r2:{s1:1.2,s2:0.6}, near:{s1:1.2,s2:0.1}, r1:{s1:1.2,s2:0}, r0:{s1:0,s2:0}}[k]);
    $('#rk-s1').value=st.s1; $('#rk-s2').value=st.s2; draw(); });
  segIn($('#rk-kind'), [['matrix','any matrix'], ...Object.entries(NAMES)], 'matrix', k=>{ st.kind=k; st.off=false; $('#rk-off').checked=false;
    if(k!=='matrix'){ if(st.s1<0.2) st.s1=1.2; if(st.s2<0.2) st.s2=0.6; $('#rk-s1').value=st.s1; $('#rk-s2').value=st.s2; st.t=Math.max(st.t,60); $('#rk-t').value=st.t; }
    draw(); });
  segIn($('#rk-r'), [[1,'r = 1'],[2,'r = 2']], 1, k=>{ st.r=+k; draw(); });
  $('#rk-t').addEventListener('input',e=>{ run=false; $('#rk-play').textContent='Train'; st.t=+e.target.value; draw(); });
  $('#rk-play').onclick=()=>{ if(st.t>=150) st.t=0; run=!run; $('#rk-play').textContent=run?'Pause':'Train'; if(run) loop(); };
  $('#rk-off').addEventListener('change',e=>{ st.off=e.target.checked; draw(); });
  draw();
})();

/* ---------------- the worked example, for every variant ---------------- */
(function(){
  if(!$('#we-eq')) return;
  const W0=[[1,0,0],[0,2,0],[0,0,3]], b=[1,2,3], a=[2,0,1];
  const isInt=v=>typeof v!=='number' || Math.abs(v-Math.round(v))<1e-9;
  /* one number format per matrix: integers stay integers, otherwise every cell gets 3 decimals, so columns line up */
  const M=(rows,cls)=>{ const all=rows.flat(), dec=!all.every(isInt);
    const fmt=v=>typeof v==='string'?v:(dec?v.toFixed(3):String(Math.round(v)));
    return `<span class="lz-mat ${cls||''}" style="grid-template-columns:repeat(${rows[0].length},auto)">${all.map(v=>`<span>${fmt(v)}</span>`).join('')}</span>`; };
  const col=v=>v.map(x=>[x]), row=(...p)=>`<div class="lz-eqrow">${p.join('')}</div>`, L=t=>`<span class="lz-lab">${t}</span>`, N=t=>`<span class="lz-note">${t}</span>`;
  /* colour key used in every variant */
  const cB=t=>`<span class="tb">${t}</span>`, cA=t=>`<span class="ta">${t}</span>`, cS=t=>`<span class="ts">${t}</span>`, cM=t=>`<span class="tm">${t}</span>`, cP=t=>`<span class="tp">${t}</span>`, cW=t=>`<span class="tw">${t}</span>`, cV=t=>`<span class="tv">${t}</span>`, cN=t=>`<span class="tn">${t}</span>`, cD=t=>`<span class="td">${t}</span>`;
  const DIFF={lora:['--accent','the reference: B&middot;A starts at zero'], rslora:['--new','only the scale '+cS('s')], dora:['--old','a length '+cM('m')+' per row, outside B&middot;A'],
              pissa:['--warn','the start: '+cB('B')+', '+cA('A')+' hold W&#8320;\'s '+cP('principal part')], loraplus:['--ink-2','only the optimizer: '+cB('B')+' learns 16&times; faster']};
  const legend=`<div class="lz-legend">${cB('&#9632; B what to write')}${cA('&#9632; A what to look for')}${cS('&#9632; s scale')}${cM('&#9632; m row lengths (DoRA)')}${cP('&#9632; principal part (PiSSA)')}${cW('&#9632; W&#8320; frozen')}${cV('&#9632; V, |V| in-between results')}${cN('&#9632; W&prime; the new weight')}${cD('&#9632; &Delta;W the change')}</div>`;
  const BA=b.map(x=>a.map(y=>x*y));
  const rankOf=X=>{ const S=svd(X.map(r=>Float64Array.from(r))).S; return S.filter(v=>v>1e-9*S[0]).length; };
  const V=W0.map((r,i)=>r.map((v,j)=>v+BA[i][j])), nV=V.map(r=>Math.hypot(...r)), m0=W0.map(r=>Math.hypot(...r)), g=m0.map((m,i)=>m/nV[i]);
  const Wd=V.map((r,i)=>r.map(v=>v*g[i])), dD=Wd.map((r,i)=>r.map((v,j)=>v-W0[i][j]));
  const q=Math.sqrt(3), Bp=[0,0,q], Ap=[0,0,q], P0=Bp.map(x=>Ap.map(y=>x*y)), Wr=W0.map((r,i)=>r.map((v,j)=>v-P0[i][j]));
  const C={
    lora:{eq: row(L('B ='),M(col(b),'b'),L('A ='),M([a],'a'),L(cS('s = &alpha;/r = 1/1 = 1')))
            + row(L(cD('&Delta;W')+' = '+cS('s')+' &middot; '+cB('B')+' &middot; '+cA('A')+' ='),M(col(b),'b'),L('&middot;'),M([a],'a'),L('='),M(BA,'w'),N('every row is a multiple of '+cA('(2, 0, 1)')+',<br>every column a multiple of '+cB('(1, 2, 3)')))
            + row(L(cD('&Delta;W')+' &middot; x = ('+cA('2')+'&middot;x&#8321; + '+cA('0')+'&middot;x&#8322; + '+cA('1')+'&middot;x&#8323;) &times; '+cB('(1, 2, 3)'))),
          say:'Look at the last line. Whatever input x you choose, the output is <em>some number</em> times '+cB('(1, 2, 3)')+'. '+cA('A')+' decides the number: how much of its pattern '+cA('(2, 0, 1)')+' the input contains. '+cB('B')+' decides the direction: '+cB('(1, 2, 3)')+', the knob\'s fixed mix. So all outputs of this 3 &times; 3 change lie on one line: nine numbers, but only one direction. That is rank 1. With r = 2 you add a second column to '+cB('B')+' and a second row to '+cA('A')+', and the outputs can fill a flat sheet.'},
    rslora:{eq: row(L('B ='),M(col(b),'b'),L('A ='),M([a],'a'),L(cS('s = &alpha;/&radic;r = 1/&radic;1 = 1')),N('LoRA: '+cS('s = &alpha;/r = 1/1 = 1')))
            + row(L(cD('&Delta;W')+' = '+cS('s')+' &middot; '+cB('B')+' &middot; '+cA('A')+' ='),M(BA,'w'),N('identical to LoRA at r = 1'))
            + row(L('with &alpha; = 16:'),`<table class="lz-mini"><tr><th>r</th><th>1</th><th>4</th><th>16</th><th>64</th></tr><tr><td>LoRA ${cS('s = &alpha;/r')}</td><td>16</td><td>4</td><td>1</td><td>0.25</td></tr><tr><td>rsLoRA ${cS('s = &alpha;/&radic;r')}</td><td class="ts">16</td><td class="ts">8</td><td class="ts">4</td><td class="ts">2</td></tr><tr><td>rsLoRA &divide; LoRA</td><td>1&times;</td><td>2&times;</td><td>4&times;</td><td><b>8&times;</b></td></tr></table>`),
          say:'rsLoRA uses the same '+cB('B')+', '+cA('A')+' and formula; only the scale '+cS('s')+' changes. At r = 1, &radic;r = r, so on this example it is LoRA exactly. The difference grows with the rank: plain LoRA divides by r, so with many rules each one is applied more and more weakly and large ranks learn slowly. rsLoRA divides by &radic;r, so at r = 64 it applies the same B&middot;A 8&times; more strongly. Bigger steps mean it may need a smaller learning rate.'},
    dora:{eq: row(L(cW('W&#8320;')+' ='),M(W0,'g'),L(cV('V')+' = '+cW('W&#8320;')+' + '+cS('s')+'&middot;'+cB('B')+'&middot;'+cA('A')+' ='),M(V,'v'))
            + row(L('row lengths '+cV('|V|')+' ='),M(col(nV),'v'),L(cM('m')+' ='),M(col(m0),'m'),L('row scale '+cM('m')+'/'+cV('|V|')+' ='),M(col(g),'m'))
            + row(L(cN('W&prime;')+' = ('+cM('m')+'/'+cV('|V|')+') &middot; '+cV('V')+' ='),M(Wd,'n'),L(cD('&Delta;W')+' = '+cN('W&prime;')+' &minus; '+cW('W&#8320;')+' ='),M(dD,'w'),N(`rank ${rankOf(dD)}, not 1: each row was scaled<br>by a different ${cM('m')}/${cV('|V|')}`)),
          say:`DoRA starts from the same V = ${cW('W&#8320;')} + ${cS('s')}&middot;${cB('B')}&middot;${cA('A')} as LoRA, then sets every row back to a learned length ${cM('m')}. Here ${cM('m')} is still at its start, the row lengths of ${cW('W&#8320;')} (1, 2, 3), so each row of V is shrunk back to its old length and only its <em>direction</em> changes. Each row gets its own scale (${cM(g.map(v=>v.toFixed(3)).join(', '))}), so the change is no longer B&middot;A: its rank is ${rankOf(dD)} even though B&middot;A has rank 1. Training also learns ${cM('m')}, so DoRA can stretch or shrink a row without turning it, which plain LoRA cannot.`},
    pissa:{eq: row(L(cW('W&#8320;')+' ='),M(W0,'g'),N('singular values 3, 2, 1: the strongest direction is the 3rd axis'))
            + row(L('B ='),M(col(Bp),'b'),L('A ='),M([Ap],'a'),L(cS('s')+'&middot;'+cB('B')+'&middot;'+cA('A')+' ='),M(P0,'p'),N('&radic;3 &times; &radic;3 = 3: '+cP('W&#8320;\'s principal part')))
            + row(L('frozen '+cW('W<sub>res</sub>')+' = '+cW('W&#8320;')+' &minus; '+cP('principal part')+' ='),M(Wr,'g'),N('row 3 is now all zeros'))
            + row(L(cN('W&prime;')+' at the start = '+cW('W<sub>res</sub>')+' + '+cP('s&middot;B&middot;A')+' ='),M(W0,'n'),L('&rArr; '+cD('&Delta;W = 0'))),
          say:'PiSSA uses the same formula but a different start: instead of '+cB('B')+' = 0, '+cB('B')+' and '+cA('A')+' take '+cW('W&#8320;')+'\'s strongest singular direction (here the 3rd axis, strength 3), and that '+cP('principal part')+' is subtracted from the frozen weight. The layer is unchanged at the start, but the adapter now owns '+cW('W&#8320;')+'\'s most important part, so training moves it first. The catch is the off switch: off leaves W<sub>res</sub>, whose third row is all zeros. The model would lose its strongest direction. LoRA\'s off switch gives '+cW('W&#8320;')+' back; PiSSA\'s does not.'},
    loraplus:{eq: row(L('B ='),M(col(b),'b'),L('A ='),M([a],'a'),L(cD('&Delta;W')+' = '+cS('s')+'&middot;'+cB('B')+'&middot;'+cA('A')+' ='),M(BA,'w'),N('exactly as LoRA'))
            + row(L('one training step, learning rate &eta;:'),L(cA('A &larr; A &minus; &eta;&middot;g<sub>A</sub>')),L(cB('B &larr; B &minus; <b>16</b>&middot;&eta;&middot;g<sub>B</sub>')))
            + row(L('with &eta; = 0.01:'),L(cA('A moves by 0.01&middot;g<sub>A</sub>')+','),L(cB('B moves by <b>0.16</b>&middot;g<sub>B</sub>'))),
          say:'LoRA+ changes nothing in the formula or the numbers above: '+cB('B')+', '+cA('A')+' and &Delta;W are exactly LoRA\'s. It changes the optimizer. '+cB('B')+' starts at zero and has the most distance to cover, so it gets a learning rate 16 times '+cA('A')+'\'s, and &Delta;W starts moving sooner. The catch, measured on the real hybrid in chapter 17: with a learning rate already tuned for plain LoRA, 16&times; on B overshoots.'}};
  function show(k){ const [c,txt]=DIFF[k]; const box=$('#we-eq'); box.style.setProperty('--vc', `var(${c})`);
    box.innerHTML=`<div class="lz-diff"><span class="lz-dot"></span>What this variant changes: <b>${txt}</b></div>`+C[k].eq+legend; $('#we-say').innerHTML=C[k].say; }
  segIn($('#we-kind'), [['lora','LoRA'],['rslora','rsLoRA'],['dora','DoRA'],['pissa','PiSSA'],['loraplus','LoRA+']], 'lora', show);
  show('lora');
})();

/* ---------------- chapter 3: the lines of code behind each method ---------------- */
(function(){
  const root=$('#w-code'); if(!root) return;
  const COL={lora:'--accent', rslora:'--new', dora:'--old', pissa:'--warn', loraplus:'--ink-2'};
  const WHAT={lora:'the reference: A random, B zero, s = &alpha;/r, a two-step forward',
              rslora:'one flag and one line: s = &alpha;/&radic;r',
              dora:'a new parameter m, and a forward that rescales every row',
              pissa:'a different start: B, A from W\'s SVD, and an edited frozen weight',
              loraplus:'nothing in the layer: B\'s learning rate in the optimizer'};
  try { if(window.Prism) root.querySelectorAll('.cf-c').forEach(c=>{ c.innerHTML=Prism.highlight(c.textContent, Prism.languages.python, 'python'); }); } catch(e) {}
  function show(k){ root.style.setProperty('--vc', `var(${COL[k]})`);
    root.querySelectorAll('.cf-panel').forEach(p=>p.hidden = p.dataset.k!==k);
    setClass(k, false);

    $('#cd-diff').lastChild.innerHTML='What makes it different: <b>'+WHAT[k]+'</b>'; }
  /* the class block under the switch: it becomes the selected method's own class */
  const fig=$('#cls-wrap figure.code'), code=fig.querySelector('code'), cap=fig.querySelector('figcaption');
  const orig={code:code.textContent, file:cap.querySelector('.file').textContent, lines:cap.querySelector('.lines').innerHTML, unit:cap.querySelector('.unit').textContent};
  const prog=cap.querySelector('.prog'), tog=document.createElement('button'); tog.type='button'; tog.className='cf-tog'; cap.insertBefore(tog, cap.querySelector('.copy'));
  let cur='lora', all=false;
  function setClass(k, showAll){
    cur=k; all=showAll; const t=$('#cls-'+k);
    code.textContent = all ? orig.code : t.content.textContent;
    cap.querySelector('.file').textContent = all ? orig.file : 'variants.py';
    cap.querySelector('.lines').innerHTML = all ? orig.lines : '';
    cap.querySelector('.unit').textContent = all ? orig.unit+' (all five methods)' : t.dataset.cls+' \u00b7 '+t.dataset.name+' only';
    if(prog) prog.style.display = all ? '' : 'none';
    tog.textContent = all ? 'show '+t.dataset.name+' only' : 'show lora.py\u2019s all-in-one class';
    fig.style.setProperty('--vc', root.style.getPropertyValue('--vc'));
    $('#cf-intro').innerHTML = all
      ? 'This is the class exactly as it stands in <code>lora.py</code>: all five methods in one, chosen with the flags <code>rslora</code>, <code>dora</code> and <code>init</code>.'
      : (k==='loraplus'
        ? 'LoRA+ needs no new layer, so the class below is the <b>LoRA</b> class plus the LoRA+ optimizer under it. Copy it as one block: it runs on its own, and <code>python variants.py</code> checks it against <code>lora.py</code>.'
        : `The class below is <b>${t.dataset.cls}</b>: everything ${t.dataset.name} needs and nothing else, with its imports. Copy it as one block: it runs on its own, and <code>python variants.py</code> checks that it gives exactly the outputs of <code>lora.py</code>.`);
    try { if(window.Prism) Prism.highlightElement(code); } catch(e) {}
  }
  tog.addEventListener('click', ()=>setClass(cur, !all));
  segIn($('#cd-kind'), [['lora','LoRA'],['rslora','rsLoRA'],['dora','DoRA'],['pissa','PiSSA'],['loraplus','LoRA+']], 'lora', k=>{ show(k); if(window.LZ.setFile) window.LZ.setFile(k, true); });
  show('lora');
  (window.LZ=window.LZ||{}).pickMethod=k=>{ setSeg($('#cd-kind'), k); show(k); };
})();

/* ---------------- chapter 9: the whole file, for the chosen method ---------------- */
(function(){
  const fig=$('#wf-fig'); if(!fig) return;
  const code=fig.querySelector('code'), cap=fig.querySelector('figcaption'), sum=$('#wf-sum');
  const orig={code:code.textContent, sum:sum.textContent};
  const COL={all:'--ink-3', lora:'--accent', rslora:'--new', dora:'--old', pissa:'--warn', loraplus:'--ink-2'};
  function setFile(k, fromCh3){
    setSeg($('#wf-kind'), k);
    fig.style.borderLeft=`4px solid var(${COL[k]})`;
    if(k==='all'){ code.textContent=orig.code; cap.querySelector('.file').textContent='lora.py'; cap.querySelector('.unit').textContent='complete file: all five methods'; sum.textContent=orig.sum; }
    else { const t=$('#file-'+k), txt=t.content.textContent, n=txt.split('\n').length;
      code.textContent=txt; cap.querySelector('.file').textContent=t.dataset.file; cap.querySelector('.unit').textContent=t.dataset.name+' only: lora.py with the other methods taken out';
      sum.textContent=`The complete ${t.dataset.file}: ${t.dataset.name} only (${n} lines)`; }
    try { if(window.Prism) Prism.highlightElement(code); } catch(e) {}
    if(!fromCh3 && k!=='all' && window.LZ.pickMethod) window.LZ.pickMethod(k);
  }
  segIn($('#wf-kind'), [['all','all five (lora.py)'],['lora','LoRA'],['rslora','rsLoRA'],['dora','DoRA'],['pissa','PiSSA'],['loraplus','LoRA+']], 'all', k=>{ setFile(k, false); $('#wf-details').open=true; });
  (window.LZ=window.LZ||{}).setFile=setFile;
})();

/* ---------------- chapter 20: pick a method from five questions ---------------- */
(function(){
  const box=$('#pk-qs'); if(!box) return;
  const Q=[['off','Do you need the off switch, or several adapters on one shared base model?'],
           ['big','Is the change big enough that you plan a large rank (64 or more)?'],
           ['small','Do you want the most quality out of a small rank, and can you accept slower training steps?'],
           ['steps','Are training steps expensive (a large model), and can you re-tune the learning rate?'],
           ['ship','Will you merge and ship one single task, and does it mostly adjust what the model already does well?']];
  const ans={off:'yes', big:'no', small:'no', steps:'no', ship:'no'};
  Q.forEach(([k,q])=>{ const row=document.createElement('div'); row.className='lz-q'; row.innerHTML=`<span>${q}</span><div class="seg" id="pk-${k}"></div>`; box.appendChild(row);
    segIn(row.querySelector('.seg'), [['yes','yes'],['no','no']], ans[k], v=>{ ans[k]=v; draw(); }); });
  function draw(){
    const use=[], why=[], flags=[];
    if(ans.ship==='yes' && ans.off==='no' && ans.small==='no'){ use.push('pissa'); flags.push('init="pissa"'); why.push('<b>PiSSA</b>: one task, merged and shipped, adjusting what the weight already does: start from its strongest directions.'); }
    else if(ans.small==='yes'){ use.push('dora'); flags.push('dora=True'); why.push('<b>DoRA</b>: a learned length per row gives a small rank more freedom.'); }
    if(ans.ship==='yes' && ans.off==='yes') why.push('Not PiSSA: you need the off switch, and PiSSA edits the frozen weight.');
    if(ans.ship==='yes' && ans.small==='yes' && ans.off==='no') why.push('Not PiSSA together with DoRA: in <code>lora.py</code> that pair changes the model before training starts. DoRA was chosen; drop it to try PiSSA instead.');
    if(ans.big==='yes'){ use.push('rslora'); flags.push('rslora=True'); why.push('<b>rsLoRA</b> scale: at rank 64 and up, &alpha;/r makes each direction too weak; &alpha;/&radic;r keeps it learning. Lower the learning rate.'); }
    const r = ans.big==='yes' ? 128 : (ans.small==='yes' ? 4 : 8);
    if(!use.length || (use.length===1 && use[0]==='rslora')) why.unshift('<b>LoRA</b> as the base: the default that works almost everywhere, with an exact off switch.');
    let code=`L.inject(model, targets, r=${r}, alpha=${2*r}${flags.length?', '+flags.join(', '):''})`;
    let opt='opt = torch.optim.AdamW(L.param_groups(model, lr))';
    if(ans.steps==='yes'){ use.push('loraplus'); opt='opt = torch.optim.AdamW(L.param_groups(model, lr, b_ratio=16))   # LoRA+: lower lr'; why.push('<b>LoRA+</b> optimizer on top: B learns 16&times; faster, so fewer steps; tune the learning rate down.'); }
    const names={lora:'LoRA',rslora:'rsLoRA',dora:'DoRA',pissa:'PiSSA',loraplus:'LoRA+'};
    const title = (use.filter(k=>k!=='loraplus').length ? use.filter(k=>k!=='loraplus').map(k=>names[k]).join(' + ') : 'LoRA') + (use.includes('loraplus')?' with the LoRA+ optimizer':'');
    $('#pk-out').innerHTML=`Recommended: <b>${title}</b>, rank ${r}<br>${why.join('<br>')}<br><code>${code}</code><br><code>${opt}</code>`;
    const on=new Set(use.length?use:['lora']); if(!use.some(k=>k!=='loraplus')) on.add('lora');
    document.querySelectorAll('.lz-which tr[data-k]').forEach(tr=>tr.classList.toggle('on', on.has(tr.dataset.k)));
  }
  draw();
})();

/* ---------------- merge it yourself (chapter 18) ---------------- */
(function(){
  const box=$('#mg-mats'); if(!box) return;
  const n=6, r=2, alpha=4, g=rng(7);
  const W0=mat(n,n,()=>randn(g)*0.55);
  const A1=mat(r,n,()=>randn(g)*0.45), B1=mat(n,r,()=>randn(g)*0.45);           // a trained adapter (LoRA, rsLoRA, LoRA+, DoRA)
  const mgain=W0.map(row=>rnorm(row)*Math.exp(0.3*randn(g)));                           // DoRA's learned row lengths
  const sv=svd(W0), sP=alpha/r;                                                   // PiSSA: the top-r singular directions
  const B0=mat(n,r,(i,k)=>sv.U[i][k]*Math.sqrt(sv.S[k]/sP)), A0=mat(r,n,(k,j)=>Math.sqrt(sv.S[k]/sP)*sv.V[j][k]);
  const Wres=madd(W0, mm(B0,A0), -sP);
  const Bp=madd(B0, mat(n,r,()=>randn(g)*0.25)), Ap=madd(A0, mat(r,n,()=>randn(g)*0.25));
  const xin=mat(n,1,()=>randn(g));
  const K={
    lora:    {name:'LoRA',   col:'--accent', s:alpha/r,           W:W0,   A:A1, B:B1, unit:'merge_lora'},
    rslora:  {name:'rsLoRA', col:'--new',    s:alpha/Math.sqrt(r), W:W0,   A:A1, B:B1, unit:'merge_rslora'},
    dora:    {name:'DoRA',   col:'--old',    s:alpha/r,           W:W0,   A:A1, B:B1, m:mgain, unit:'merge_dora'},
    pissa:   {name:'PiSSA',  col:'--warn',   s:sP,                W:Wres, A:Ap, B:Bp, unit:'merge_pissa'},
    loraplus:{name:'LoRA+',  col:'--ink-2',  s:alpha/r,           W:W0,   A:A1, B:B1, unit:'merge_loraplus'} };
  const sBA=k=>msc(mm(K[k].B,K[k].A), K[k].s);
  const merged=k=>{ const v=madd(K[k].W, sBA(k)); if(!K[k].m) return v; return v.map((row,i)=>{ const f=K[k].m[i]/rnorm(row); return Float64Array.from(row, t=>t*f); }); };
  const fmt=v=>Math.abs(v)<1e-3&&v!==0 ? v.toExponential(0) : v.toFixed(3);
  const relDiff=(X,Y)=>Math.sqrt(fro2(madd(X,Y,-1))/fro2(Y));
  let kind='lora', state='adapter';                         // 'adapter' | 'merged' | 'sub'
  const S=(t,c)=>`<span style="color:var(${c});font-weight:700">${t}</span>`;
  const SAY={
    lora:{adapter:'The layer stores the frozen W plus A and B, and runs two paths: W&middot;x and s&middot;B&middot;(A&middot;x). Press <b>Merge</b>.',
          merged:'Merged: W&prime; = W + s&middot;B&middot;A was computed once and written into the layer. A and B are deleted; the layer is a plain nn.Linear of the original size, and its output is the adapted output.',
          sub:'Subtracting s&middot;B&middot;A from W&prime; gives W back, to float precision: LoRA\'s change is a plain sum, so it can be taken out again, as long as you kept the adapter file.'},
    rslora:{adapter:'rsLoRA stores the same things as LoRA. Only the scale differs, s = &alpha;/&radic;r instead of &alpha;/r, and that number is used once during the merge.',
          merged:'Merged exactly as LoRA, with s = &alpha;/&radic;r. After merging nothing tells you it was rsLoRA: the scale is baked into W&prime;.',
          sub:'As LoRA: subtraction gives W back, provided you subtract with the same s = &alpha;/&radic;r.'},
    dora:{adapter:'DoRA stores W, A, B and one length per row, m. It takes each row\'s <em>direction</em> from V = W + s&middot;B&middot;A and its <em>length</em> from m.',
          merged:'Merged: W&prime; = m&middot;V/&#8214;V&#8214;, row by row. A, B and m are deleted. Each row of W&prime; now has exactly the length m asked for (see the readout).',
          sub:'Subtracting s&middot;B&middot;A does <b>not</b> give W back: the rows were rescaled, not shifted. Keep the original weights if you need them.'},
    pissa:{adapter:'PiSSA\'s stored weight is not the original W: at the start its strongest '+r+' directions were moved into B and A. The layer stores W<sub>res</sub> = W &minus; s&middot;B&#8320;&middot;A&#8320;.',
          merged:'Merged: W&prime; = W<sub>res</sub> + s&middot;B&middot;A, the same sum as LoRA. The merged weight is right; the catch is only in getting the original back, or in shipping A and B alone.',
          sub:'Subtracting s&middot;B&middot;A gives W<sub>res</sub>, the edited weight, not the original W. To reach W you also need B&#8320;&middot;A&#8320;, the values right after inject.'},
    loraplus:{adapter:'LoRA+ trains B 16&times; faster than A, but the layer is plain LoRA. The optimizer is not part of the model, so there is nothing extra to merge.',
          merged:'Merged exactly as LoRA. The faster learning rate for B only changed which A and B training reached.',
          sub:'As LoRA: subtraction gives W back.'} };
  function draw(){
    const k=kind, c=K[k], Wm=merged(k), mx=maxabs(W0, Wm, sBA(k), c.W);
    $('#w-merge').style.setProperty('--vc', `var(${c.col})`);
    box.innerHTML='';
    const op=t=>{ const d=document.createElement('div'); d.className='lz-op'; d.innerHTML=t; box.appendChild(d); };
    const hm=(M,lab,dim)=>{ const h=heatmap(box,n,n,lab,18,{cell:(i,j,v)=>fmt(v)}); h.set(M,mx); if(dim) h.wrap.style.opacity=.28; return h; };
    if(state==='adapter'){
      hm(c.W, k==='pissa'?'stored W<sub>res</sub> (frozen)':'stored W (frozen)');
      op('+');
      hm(sBA(k), `s&middot;B&middot;A (s = ${c.s.toFixed(2)})`);
      op(c.m ? '&rarr; rows set to length m &rarr;' : '=');
      hm(Wm, 'what the layer acts as: recomputed on every input, never stored');
    } else if(state==='merged'){
      hm(Wm, S('W&prime;','--vc')+' stored (merged)');
      op('&nbsp;');
      hm(sBA(k), 'A, B'+(c.m?', m':'')+': deleted', true);
    } else {
      const back=madd(Wm, sBA(k), -1);
      hm(Wm, 'W&prime; (merged)'); op('&minus;'); hm(sBA(k), 's&middot;B&middot;A'); op('=');
      hm(back, 'result'); op('vs'); hm(W0, 'the original W');
    }
    const yA=mm(Wm,xin), stored=n*n+(state==='merged'?0:2*n*r+(c.m?n:0));
    const lines=[];
    lines.push(`numbers stored in this layer: <b>${stored}</b>`+(state==='merged'?` (the original layer: ${n*n})`:` = W ${n*n} + A ${r*n} + B ${n*r}`+(c.m?` + m ${n}`:'')));
    lines.push(`for a 768&times;768 layer at r = 8: ${state==='merged'?'589,824, the original size':(589824+2*768*8+(c.m?768:0)).toLocaleString('en-US')+' before merging'}`);
    if(state==='merged'){
      const yAd=madd(mm(c.W,xin), msc(mm(c.B,mm(c.A,xin)),c.s)); let y2=yAd;
      if(c.m){ const V=madd(c.W,sBA(k)); y2=mat(n,1,(i)=>yAd[i][0]*c.m[i]/rnorm(V[i])); }
      lines.push(`output for a random input, adapter path vs merged layer: differs by ${relDiff(y2,yA).toExponential(1)} (float64 rounding: identical)`);
      if(c.m) lines.push('row lengths of W&prime;: '+Wm.map(rnorm).map(v=>v.toFixed(3)).join(' ')+'<br>m (learned):&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; '+c.m.map(v=>v.toFixed(3)).join(' '));
    }
    if(state==='sub'){
      const e=relDiff(madd(Wm,sBA(k),-1), W0);
      lines.push(`result vs the original W: off by <b>${e<1e-9?e.toExponential(0):(100*e).toFixed(0)+'%'}</b> of W's size`+(e<1e-9?': exact':''));
      if(k==='pissa') lines.push(`adding s&middot;B&#8320;&middot;A&#8320; as well: off by ${relDiff(madd(madd(Wm,sBA(k),-1),mm(B0,A0),sP),W0).toExponential(0)}: exact`);
    }
    $('#mg-read').innerHTML=lines.join('<br>');
    $('#mg-say').innerHTML=SAY[k][state];
    $('#mg-merge').textContent=state==='adapter'?'Merge':'Unmerge';
    const t=$('#mg-code-'+k); const code=$('#mg-code'); code.textContent=t.innerHTML.replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&amp;/g,'&');
    const nl=code.textContent.split('\n').length, a0=+t.dataset.lines; $('#mg-lines').innerHTML=`lines ${a0}&ndash;${a0+nl-1}`; $('#mg-unit').textContent=c.unit;
    try { if(window.Prism) Prism.highlightElement(code); } catch(e) {}
  }
  segIn($('#mg-kind'), Object.entries(K).map(([k,v])=>[k,v.name]), 'lora', k=>{ kind=k; draw(); });
  $('#mg-merge').onclick=()=>{ state = state==='adapter' ? 'merged' : 'adapter'; draw(); };
  $('#mg-sub').onclick=()=>{ state='sub'; draw(); };
  $('#mg-reset').onclick=()=>{ state='adapter'; draw(); };
  draw();
})();
