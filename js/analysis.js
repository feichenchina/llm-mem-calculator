(function(){
'use strict';
const $=id=>document.getElementById(id), n=id=>Math.max(0,Number($(id).value)||0), fmt=b=>b>=1e9?(b/1e9).toFixed(3)+' GB':b>=1e6?(b/1e6).toFixed(2)+' MB':b>=1e3?(b/1e3).toFixed(1)+' KB':b.toFixed(0)+' B', num=x=>Number.isFinite(x)?Math.floor(x).toLocaleString('en-US'):'—';
const gpuOptions=GPU_OPTIONS;
MODEL_DATA.models.forEach(m=>{const o=document.createElement('option');o.value=m.id;o.textContent=m.label;$('model').appendChild(o)});
gpuOptions.forEach(g=>{const o=document.createElement('option');o.value=g.id;o.textContent=g.label;$('gpu').appendChild(o)});
$('model').value=MODEL_DATA.models.some(m=>m.id==='deepseek-v4-pro')?'deepseek-v4-pro':MODEL_DATA.models[0].id;
$('gpu').value='h200_141';
let mode='theory';
document.querySelectorAll('.a-tab').forEach(b=>b.addEventListener('click',()=>{mode=b.dataset.mode;document.querySelectorAll('.a-tab').forEach(x=>x.classList.toggle('active',x===b));document.querySelectorAll('.a-mode').forEach(x=>x.classList.toggle('active',x.id===mode));render()}));
['model','gpu','gpuCount','ctx','tp','pp','dp','ep','wt','kv','inputTokens','outputTokens','ttftSla','tpotSla','flops','hbm','link','efficiency','preTps','decTps','measTtft','measTpot'].forEach(id=>$(id).addEventListener('change',render));
$('run').addEventListener('click',render);
$('themeToggle').addEventListener('click',()=>{const d=document.documentElement.getAttribute('data-theme')==='dark'?'light':'dark';document.documentElement.setAttribute('data-theme',d);localStorage.setItem('kv-theme',d)});
try{const t=localStorage.getItem('kv-theme');if(t)document.documentElement.setAttribute('data-theme',t)}catch(e){}
function render(){
 const model=MODEL_DATA.models.find(m=>m.id===$('model').value);if(!model)return;
 const ctx=Math.max(1,n('ctx')),tp=Math.max(1,n('tp')),pp=Math.max(1,n('pp')),dp=Math.max(1,n('dp')),ep=Math.max(1,n('ep')),wt=n('wt')||1,kv=n('kv')||2;
 const kvRes=calcKvCache(model,ctx,kv,kv,{includeDraft:false,includeLinear:true});
 const totalKv=kvRes.kvBytes+kvRes.idxBytes+(kvRes.globalCacheBytes||0);
 const perTok=kvRes.perTokenBytes||totalKv/ctx;
 $('perToken').textContent=fmt(perTok);$('seqKv').textContent=fmt(totalKv);
 const deploy=calcDeploy(model,{wtPrecB:wt,kvPrecB:kv,idxB:kv,tokens:ctx,batch:1,tp,pp,ep,cp:1,dp,idxTp:tp,includeDraft:false,includeLinear:true,gpuId:$('gpu').value,mode:'unified'});
 const memConc=deploy.maxConcurrency;
 $('memConc').textContent=memConc==null?'—':num(memConc);
 const L=model.fields.num_hidden_layers||1;
 const kvLayers=Array.isArray(kvRes.kvLayerBytes)?kvRes.kvLayerBytes:null;
 const idxLayers=Array.isArray(kvRes.idxLayerBytes)?kvRes.idxLayerBytes:null;
 const linLayers=Array.isArray(kvRes.linearLayerBytes)?kvRes.linearLayerBytes:null;
 let rows='',sum=0;
 for(let i=0;i<L;i++){
  const main=kvLayers?kvLayers[i]||0:(kvRes.mainKvBytes||kvRes.kvBytes)/L;
  const idx=idxLayers?idxLayers[i]||0:(kvRes.idxBytes||0)/L;
  const lin=linLayers?linLayers[i]||0:0;
  const layer=main+lin+idx;sum+=layer;
  const kind=lin>0?'Linear / Hybrid':(idx>0?'Attention + Indexer':'Attention');
  rows+='<tr><td>'+(i+1)+'</td><td>'+kind+'</td><td>'+fmt(main+lin)+'</td><td>'+fmt(idx)+'</td><td>'+fmt(layer)+'</td><td>'+((totalKv>0?layer/totalKv*100:0).toFixed(2))+'%</td></tr>';
 }
 $('layerRows').innerHTML=rows||'<tr><td colspan="6">暂无分层数据</td></tr>';
 $('layerNote').textContent='分层数据合计 '+fmt(sum)+'；全模型总 KV/状态 '+fmt(totalKv)+'。若模型公式未暴露逐层数组，则按层均摊展示，具体混合层分布需以模型结构实现为准。';
 const wf=model.weight_fields||{},hidden=wf.hidden_size||model.fields.hidden_size||0,params=calcWeight(model,wt).totalParams||0;
 const bpe=2, seqTokens=Math.max(1,n('inputTokens'));
 const tpBytesPerLayer=tp>1?2*(tp-1)/tp*hidden*bpe*2:0;
 const tpTotal=tpBytesPerLayer*L;
 const ppBytes=pp>1?hidden*bpe*seqTokens*(pp-1):0;
 const topk=Math.max(1,wf.num_experts_per_tok||1);
 const epBytes=ep>1&&wf.n_routed_experts?2*seqTokens*topk*hidden*bpe*(ep-1)/ep:0;
 const cpBytes=1; 
 const fmtComm=x=>fmt(x)+' / step';
 $('commRows').innerHTML=[
 ['TP','Attention / MLP All-Reduce',fmtComm(tpBytesPerLayer),fmt(tpTotal),'Ring payload 约 2(P−1)/P × hidden × dtype × 2 次 collective / layer'],
 ['PP','Pipeline activation send',fmtComm(pp>1?hidden*bpe*seqTokens:0),fmt(ppBytes),'每个 stage 边界传递 hidden states；按 Prefill 输入 token 数估算'],
 ['EP','MoE token dispatch + combine',fmtComm(wf.n_routed_experts?epBytes/Math.max(1,L):0),fmt(epBytes),'按 top-k、hidden size 和 EP 分片比例估算；仅 MoE 层产生'],
 ['DP','Replica 分流','0 B','0 B','纯推理 DP 通常不做逐 Token 梯度/参数同步；不含负载均衡元数据'],
 ['CP','Context parallel','需实现相关参数','需实现相关参数','Ring KV/Attention 通信取决于 CP 算法、序列分块和注意力类型，暂不伪造固定数值']
 ].map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
 const gpu=gpuOptions.find(g=>g.id===$('gpu').value),gpuCount=Math.max(1,n('gpuCount'));
 const gpuMatch=tp*pp*dp===gpuCount;
 const theoretical=theory({params,wt,hidden,ctx,seqTokens,tp,ep,pp,gpu,perTok,memConc,totalKv,modelLayers:L,topk:Math.max(1,wf.num_experts_per_tok||1),weightPerGPU:deploy.weightPerGPU,dp});
 const measured=measure(memConc);
 $('theoryTps').textContent=num(theoretical.tps);$('theoryTpot').textContent=theoretical.tpot.toFixed(2);$('theoryTtft').textContent=theoretical.ttft.toFixed(0);
 $('theoryConc').textContent=theoretical.conc==null?'—':num(theoretical.conc);
 $('measDecConc').textContent=num(measured.decConc);$('measPreStatus').textContent=measured.prefillOK?'PASS':'FAIL';$('measPreStatus').className=measured.prefillOK?'a-good':'a-bad';
 $('measConc').textContent=measured.conc==null?'—':num(measured.conc);$('measFinal').textContent=measured.conc==null?'—':num(measured.conc);
 const chosen=mode==='theory'?theoretical.conc:measured.conc;
 $('finalConc').textContent=chosen==null?'—':num(chosen);$('finalSub').textContent=mode==='theory'?'理论模型 · 显存/性能/SLA 取最小': '实测基线 · P95 SLA 约束';
 $('slaWarning').textContent=(gpuMatch?'GPU 数量与 TP×PP×DP 一致。':'配置提醒：GPU 数量 '+gpuCount+' 与 TP×PP×DP='+tp*pp*dp+' 不一致。')+' 理论估算参数来自用户输入，通信模型为近似 payload；当前显存并发使用现有 Deploy 估算。激活峰值、碎片、KV block、调度策略和多租户开销需通过实机压测校准。';
}
function theory(x){
 const gpus=Math.max(1,n('gpuCount')),eff=Math.min(1,Math.max(.01,n('efficiency'))),flops=n('flops')*1e12,hbm=n('hbm')*1e12,link=n('link')*1e9;
 const totalParams=x.params||1, weightBytes=totalParams*x.wt, perTokenFlops=2*totalParams;
 const computeTps=flops*gpus*eff/perTokenFlops;
 const bandwidthTps=hbm*eff*Math.max(1,x.dp||1)/Math.max(1,x.weightPerGPU||weightBytes);
 const tps=Math.max(0,Math.min(computeTps,bandwidthTps));
 const layers=x.modelLayers||1, hidden=x.hidden||0, tp=Math.max(1,x.tp), ep=Math.max(1,x.ep);
 const tpPayload=tp>1?4*layers*hidden*2*(tp-1)/tp:0;
 const epPayload=ep>1?2*layers*Math.max(1,(x.model&&x.model.weight_fields&&x.model.weight_fields.num_experts_per_tok)||1)*hidden*2*(ep-1)/ep:0;
 const commMs=link>0?(tpPayload+epPayload)/link*1000:0;
 const computeMs=1000*perTokenFlops/Math.max(1,flops*gpus*eff);
 const memoryMs=1000*weightBytes/Math.max(1,hbm*gpus*eff);
 const tpot=computeMs+memoryMs+commMs;
 const ttft=1000*(2*totalParams*n('inputTokens'))/Math.max(1,flops*gpus*eff);
 const slaOK=ttft<=n('ttftSla')&&tpot<=n('tpotSla');
 const perfConc=Math.floor(tps*n('tpotSla')/1000);
 return {tps,tpot,ttft,conc:x.memConc==null?null:(slaOK?Math.min(x.memConc,perfConc):0)};
}
function measure(mem){
 const dec=n('decTps'),pre=n('preTps'),ttft=n('measTtft'),tpot=n('measTpot');
 const prefillOK=ttft<=n('ttftSla')&&ttft>0&&tpot>0&&tpot<=n('tpotSla');
 const decConc=Math.floor(dec*n('tpotSla')/1000);
 return {decConc,prefillOK,conc:mem==null?null:(prefillOK?Math.min(mem,decConc):0)};
}
render();
})();