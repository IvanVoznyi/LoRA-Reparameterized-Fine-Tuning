const DATA = @@DATA@@;
const $ = s => document.querySelector(s);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent, text){ const e=document.createElementNS(NS, tag); for(const k in attrs) e.setAttribute(k, attrs[k]); if(text!=null) e.textContent=text; if(parent) parent.appendChild(e); return e; }
try { if (window.Prism) Prism.highlightAll(); } catch(e) {}
document.querySelectorAll('button.copy').forEach(b => b.addEventListener('click', () => {
  const code = b.closest('figure').querySelector('code'); const text = code.textContent;
  const done = ok => { b.textContent = ok ? 'Copied' : 'Selected - press Ctrl/Cmd+C'; setTimeout(()=>b.textContent='Copy', 1800); };
  const select = () => { const r=document.createRange(); r.selectNodeContents(code); const s=getSelection(); s.removeAllRanges(); s.addRange(r); done(false); };
  try { navigator.clipboard.writeText(text).then(()=>done(true), select); } catch(e) { select(); }
}));
(function(){
  const box=$('#toclinks'); let n=0, partIdx=0;
  const parts=['The idea','Build it','Measure it','Use it'];
  document.querySelectorAll('main > .part-title, main > section.chapter').forEach(s=>{
    if (s.classList.contains('part-title')) { const d=document.createElement('div'); d.className='part'; d.textContent='Part '+['I','II','III','IV'][partIdx]+' · '+parts[partIdx]; partIdx++; box.appendChild(d); return; }
    n++; const a=document.createElement('a'); a.href='#'+s.id; a.innerHTML='<span>'+n+'</span><span></span>'; a.lastChild.innerHTML=s.dataset.toc; box.appendChild(a);
  });
  const links=[...box.querySelectorAll('a')];
  const io=new IntersectionObserver(es=>{ es.forEach(e=>{ if(e.isIntersecting) links.forEach(l=>l.classList.toggle('on', l.getAttribute('href')==='#'+e.target.id)); }); }, {rootMargin:'-20% 0px -70% 0px'});
  document.querySelectorAll('section.chapter').forEach(s=>io.observe(s));
  if (matchMedia('(max-width:1000px)').matches) $('#tocd').open=false;
})();
(function(){
  const btn=$('#toctog'); if(!btn) return;
  const set=off=>{ document.body.classList.toggle('toc-off', off); btn.setAttribute('aria-expanded', String(!off));
    btn.title = off ? 'Show the chapter list' : 'Hide the chapter list'; };
  let off=false; try { off = localStorage.getItem('lora-toc-off')==='1'; } catch(e) {}
  set(off);
  // keep the paragraph you are reading in place while the text column changes width
  const anchor=()=>{ const m=$('main').getBoundingClientRect(); let el=document.elementFromPoint(m.left+Math.min(m.width/2, 300), 90);
    while (el && el.parentElement && el.parentElement.tagName!=='SECTION' && el.parentElement.tagName!=='MAIN') el=el.parentElement;
    return el && $('main').contains(el) ? el : null; };
  btn.addEventListener('click', ()=>{
    const el=anchor(), y0=el ? el.getBoundingClientRect().top : 0, t0=performance.now();
    off=!off; set(off); try { localStorage.setItem('lora-toc-off', off?'1':'0'); } catch(e) {}
    setTimeout(()=>window.dispatchEvent(new Event('resize')), 320);   // widgets that measure themselves redraw at the new width
    if (!el) return;
    const keep=()=>{ const d=el.getBoundingClientRect().top-y0; if (Math.abs(d)>0.5) window.scrollBy({top:d, behavior:'instant'}); if (performance.now()-t0<400) requestAnimationFrame(keep); };
    requestAnimationFrame(keep);
  });
})();
function seg(box, items, onpick, multi){
  items.forEach(([k,label],i)=>{ const b=document.createElement('button'); b.type='button'; b.textContent=label; b.dataset.k=k; b.setAttribute('aria-pressed', multi ? 'true' : i===0); box.appendChild(b); });
  box.addEventListener('click',e=>{ const b=e.target.closest('button'); if(!b) return;
    if(multi){ b.setAttribute('aria-pressed', b.getAttribute('aria-pressed')!=='true'); } else { [...box.children].forEach(x=>x.setAttribute('aria-pressed', x===b)); }
    onpick(b.dataset.k); });
}
/* what a rank costs */
(function(){
  const R=[1,2,4,8,16,32,64,128]; const shapes=DATA.shapes; let shape=Object.keys(shapes)[0];
  function draw(){
    const r=R[+$('#pm-r').value]; $('#pm-rv').textContent=r;
    const [o,i]=shapes[shape], full=o*i, lora=r*(o+i);
    const row=(label,v,col)=>`<div class="bar"><span>${label}</span><span class="t"><i style="width:${Math.max(0.4,100*v/full)}%;background:var(${col})"></i></span><span class="num">${v.toLocaleString()}</span></div>`;
    $('#pm-bars').innerHTML=row('full &Delta;W',full,'--old')+row('LoRA r='+r,lora,'--accent');
    $('#pm-read').innerHTML=`B is ${o}&times;${r}, A is ${r}&times;${i}: <b>${(full/lora).toFixed(1)}&times;</b> fewer numbers than the full change`+(lora>=full?' &mdash; at this rank LoRA saves nothing':'')+`.<br>Largest rank the change can have: <b>${Math.min(r,o,i)}</b> of a possible ${Math.min(o,i)}.`;
  }
  seg($('#pm-shape'), Object.keys(shapes).map(k=>[k,k]), k=>{ shape=k; draw(); });
  $('#pm-r').addEventListener('input', draw); draw();
})();
/* singular value spectra */
(function(){
  const S=DATA.spectra, keys=Object.keys(S), cols=['--accent','--new','--old','--warn'], shown={}; keys.forEach(k=>shown[k]=true);
  const svg=$('#sp-svg');
  seg($('#sp-runs'), keys.map(k=>[k,k]), k=>{ shown[k]=!shown[k]; draw(); }, true);
  function draw(){
    while(svg.firstChild) svg.removeChild(svg.firstChild);
    const ox=50, oy=12, W=680, H=260, N=64;
    [0,.25,.5,.75,1].forEach(t=>{ const y=oy+H-t*H; el('line',{x1:ox,x2:ox+W,y1:y,y2:y,style:'stroke:var(--rule)'},svg); el('text',{x:ox-6,y:y+4,'text-anchor':'end','font-size':11,style:'fill:var(--ink-3)'},svg,t.toFixed(2)); });
    [1,8,16,32,48,64].forEach(d=>el('text',{x:ox+(d-1)/(N-1)*W,y:oy+H+18,'text-anchor':'middle','font-size':11,style:'fill:var(--ink-3)'},svg,d));
    el('text',{x:ox+W,y:oy+H+34,'text-anchor':'end','font-size':11,style:'fill:var(--ink-3)'},svg,'direction (singular value number)');
    const x8=ox+7/(N-1)*W; el('line',{x1:x8,x2:x8,y1:oy,y2:oy+H,style:'stroke:var(--ink-3);stroke-dasharray:4 4'},svg); el('text',{x:x8+5,y:oy+12,'font-size':11,style:'fill:var(--ink-3)'},svg,'r = 8');
    keys.forEach((k,j)=>{ if(!shown[k]) return; const v=S[k].slice(0,N); let d='';
      v.forEach((s,i)=>{ d+=(i?'L':'M')+(ox+i/(N-1)*W).toFixed(1)+','+(oy+H-s*H).toFixed(1); });
      el('path',{d,fill:'none','stroke-width':2.5,style:`stroke:var(${cols[j%cols.length]})`},svg);
      const ly=oy+14+18*j; el('line',{x1:ox+W-190,x2:ox+W-168,y1:ly-4,y2:ly-4,'stroke-width':3,style:`stroke:var(${cols[j%cols.length]})`},svg);
      el('text',{x:ox+W-162,y:ly,'font-size':12,'font-weight':600,style:`fill:var(${cols[j%cols.length]})`},svg,k);
    });
  }
  draw();
})();
