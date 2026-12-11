const $ = id => document.getElementById(id);
const money = x => new Intl.NumberFormat('en-CA',{style:'currency',currency:'CAD',maximumFractionDigits:0}).format(x);
let version=0,timer,controller;
function payload(){
  const n=id=>{const v=Number($(id).value);if($(id).value===''||!Number.isFinite(v))throw Error('请填写所有金额。');return v;};
  if(n('assets')<=0)throw Error('当前没有可配置资产：请先建立预算和应急金，再计算ETF方案。');
  const p={universe:$('universe').value,strategies:['AI_Overlay','Anchored_Historical'],client:{
    financial_assets_cad:n('assets'),student_loan_balance_cad:n('loan'),
    cashflow_mode:'budget',monthly_take_home_income_cad:n('income'),
    essential_monthly_expenses_cad:n('essentials'),other_monthly_expenses_cad:n('other'),
    monthly_contribution_cad:0,monthly_withdrawal_cad:0,reserve_from_expenses:true,
    cash_coverage_months:n('coverage'),baseline_horizon_years:Number($('horizon').value),
    risk_aversion_coefficient:Number($('risk').value),budget_contribution_policy:$('policy').value,
    confirmed_monthly_contribution_cad:$('policy').value==='confirmed_amount'?n('amount'):null}};
  if($('shock').value)p.scenario={preset:$('shock').value,months:1,apply_monthly_cashflow:true};
  return p;
}
async function post(url,p,signal){const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p),signal});const x=await r.json();if(!r.ok)throw Error(x.error||'计算失败');return x;}
function chart(result){
  const ai=result.results.AI_Overlay.curve,mark=result.results.Anchored_Historical.curve;
  const W=760,H=300,L=70,R=16,T=16,B=42;
  const max=Math.max(...ai.map(x=>x.p90_cad),...mark.map(x=>x.median_cad),1)*1.1;
  const x=t=>L+t/result.months*(W-L-R),y=v=>H-B-v/max*(H-B-T);
  const line=(rows,k)=>rows.map((r,i)=>`${i?'L':'M'}${x(r.month_index)},${y(r[k])}`).join(' ');
  const area=line(ai,'p90_cad')+' '+[...ai].reverse().map(r=>`L${x(r.month_index)},${y(r.p10_cad)}`).join(' ')+' Z';
  let grid='';for(let i=0;i<=4;i++){const v=max*i/4;grid+=`<line x1="${L}" y1="${y(v)}" x2="${W-R}" y2="${y(v)}" stroke="#e2eaee"/><text x="${L-8}" y="${y(v)+4}" text-anchor="end" fill="#637986" font-size="11">${Math.round(v/1000)}k</text>`;}
  for(let i=0;i<=4;i++){const t=result.months*i/4;grid+=`<text x="${x(t)}" y="${H-12}" text-anchor="middle" fill="#637986" font-size="11">${(t/12).toFixed(1)}年</text>`;}
  $('chart').innerHTML=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="未来账户金额估算，横轴为之后的年数，纵轴为加元">${grid}<path d="${area}" fill="#dcefee"/><path d="${line(ai,'median_cad')}" fill="none" stroke="#147d86" stroke-width="3"/><path d="${line(mark,'median_cad')}" fill="none" stroke="#a26b17" stroke-width="2"/></svg>`;
}
function render(calc,projection){
  const b=projection.budget;
  $('transfer').textContent=money(b.actual_monthly_contribution_cad);
  $('outside').textContent=b.monthly_savings_outside_managed_account_cad===null?'未建模':money(b.monthly_savings_outside_managed_account_cad);
  const a=calc.results.AI_Overlay.after_scenario||calc.results.AI_Overlay.baseline;
  $('reserve').textContent=money(a.cash_target_cad);
  $('budget-note').textContent=b.monthly_withdrawal_cad>0?`每月预算缺口${money(b.monthly_withdrawal_cad)}，将从管理账户提款；定期投入已暂停。`:
    b.instruction_reduced_to_available_surplus?`计划转入${money(b.confirmed_instruction_cad)}，实际已按正结余减少至${money(b.actual_monthly_contribution_cad)}。`:'未转入的结余保留在管理账户之外，不计入下方资产曲线。';
  chart(projection);
  const t=projection.results.AI_Overlay.terminal;
  $('terminal').textContent=`${projection.months/12}年后：AI方案中位数${money(t.median_cad)}；p10 ${money(t.p10_cad)}，p90 ${money(t.p90_cad)}。期间计划追加${money(t.cumulative_scheduled_contributions_cad)}；金额增长不全是投资收益。`;
  const warning=b.monthly_withdrawal_cad>0||a.reserve_gap_cad>.005||t.fraction_paths_with_unfunded_withdrawals>0;
  $('cash-warning').hidden=!warning;
  $('cash-warning').textContent=`先关注现金预算：当前应急金缺口${money(a.reserve_gap_cad)}；模拟中出现未覆盖支出的路径比例${(100*t.fraction_paths_with_unfunded_withdrawals).toFixed(1)}%。这不是现实事件概率预测。`;
  const rows=Object.entries(a.amounts_cad).filter(([k,v])=>v>.001).map(([k,v])=>`<tr><td>${k}</td><td>${money(v)}</td><td>${(100*a.weights[k]).toFixed(1)}%</td></tr>`).join('');
  $('allocation').innerHTML=`<table><thead><tr><th>资产</th><th>金额CAD</th><th>账户权重</th></tr></thead><tbody>${rows}</tbody></table>`;
  $('allocation-note').textContent=a.explanation_cn;
}
async function refresh(){
  const my=++version;controller?.abort();controller=new AbortController();const {signal}=controller;
  $('error').textContent='';$('output').hidden=true;$('status').textContent='正在按当前设置重新计算…';
  try{
    const p=payload();const [calc,projection]=await Promise.all([post('/api/calculate',p,signal),post('/api/project',{...p,projection:{months:Number($('horizon').value)*12,paths:1000}},signal)]);
    if(my!==version)return;render(calc,projection);$('output').hidden=false;$('status').textContent='已按当前设置更新 · 未来金额为假设估算';
  }catch(e){if(my!==version||e.name==='AbortError')return;$('error').textContent=e.message;$('status').textContent='当前输入未生成有效结果；旧结果已隐藏。';}
}
function schedule(){clearTimeout(timer);++version;controller?.abort();$('output').hidden=true;$('status').textContent='设置已改变，等待重新计算…';$('amount-label').hidden=$('policy').value!=='confirmed_amount';timer=setTimeout(refresh,700);}
$('settings').addEventListener('input',schedule);$('settings').addEventListener('change',schedule);
$('settings').addEventListener('submit',e=>{e.preventDefault();clearTimeout(timer);refresh();});
async function start(){try{const r=await fetch('/api/meta');if(!r.ok)throw Error('模型尚未就绪');const m=await r.json();
  $('data-note').textContent=`市场数据截至${m.latest_market_data_date}。此页面是历史数据驱动的研究演示，不是实时交易网站。U1为三只ETF，U2为八只ETF（含新兴市场、房地产与基建）。`;
  const presets=Object.keys(m.scenario_presets);
  // Use server metadata instead of assuming preset identifiers.
  const aliases={Geopolitical_crisis:'Geopolitical',Unemployment:'Unemployment',Lottery_windfall:'Lottery'};
  [...$('shock').options].forEach(o=>{if(o.value&&!presets.includes(o.value)){const match=presets.find(k=>k.toLowerCase().includes((aliases[o.value]||o.value).toLowerCase()));if(match)o.value=match;else o.disabled=true;}});
  await refresh();}catch(e){$('status').textContent='连接失败';$('error').textContent=e.message;}}
start();
