"""Framework-neutral member-4 interface. No filesystem paths accepted from a form.

from portfolio_web_interface import PortfolioService
service = PortfolioService()             # Load the supplied workbook once.
result = service.calculate(payload)       # Allocation and optional stress cashflow path.
history = service.run_backtest(payload)   # Actual recomputation for this client's inputs.

All weights/returns are DECIMALS; monetary values are CAD.
No model parameters are refitted using future observations or adjusted by the UI.
"""
from __future__ import annotations
from collections import OrderedDict
import copy
import json
import math
from pathlib import Path
import re
import tempfile
import threading
import time
import numpy as np
import pandas as pd
import portfolio_model_improved as model
from portfolio_data import ASSET_METADATA

ROOT=Path(__file__).resolve().parent
DEFAULT_STRATEGIES=['AI_Overlay','Anchored_Historical','Markowitz']
CLIENT_FIELDS={
 'financial_assets_cad','student_loan_balance_cad','gross_annual_income_cad',
 'essential_monthly_expenses_cad','cash_coverage_months','minimum_cash_reserve_cad',
 'reserve_from_expenses','monthly_contribution_cad','monthly_withdrawal_cad',
 'cashflow_mode','monthly_take_home_income_cad','other_monthly_expenses_cad',
 'budget_contribution_policy','confirmed_monthly_contribution_cad',
 'risk_aversion_coefficient','baseline_horizon_years'}
PRESETS={}
for item in model.core.DEFAULT_SCENARIOS:
    p={'preset':item['name'],'months':1,'apply_monthly_cashflow':False}
    for k in ['instant_returns','monthly_mean_shifts','volatility_multiplier','correlation_stress']:
        if k in item:p[k]=copy.deepcopy(item[k])
    if 'contribution_cad' in item:p['one_off_inflow_cad']=item['contribution_cad']
    if 'emergency_withdrawal_cad' in item:p['one_off_expense_cad']=item['emergency_withdrawal_cad']
    if 'future_surplus_cad' in item:p['recovery_inflow_cad']=item['future_surplus_cad']
    if 'available_income_for_essentials_cad' in item:
        # The original unemployment assumption covers essentials only.
        p['client_updates']={'cashflow_mode':'budget','monthly_take_home_income_cad':float(item['available_income_for_essentials_cad']),
                            'other_monthly_expenses_cad':0.,'monthly_contribution_cad':0.,'monthly_withdrawal_cad':0.}
        p['apply_monthly_cashflow']=True
    PRESETS[item['name']]=p
SCENARIO_FIELDS={'preset','months','apply_monthly_cashflow','client_updates',
 'instant_returns','monthly_mean_shifts','volatility_multiplier','correlation_stress',
 'one_off_inflow_cad','one_off_expense_cad','recovery_inflow_cad'}


def number(value,name,minimum=0.,maximum=1e10):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError(f'{name} 必须是有限数值，不能是文本或布尔值。')
    if not minimum<=value<=maximum:raise ValueError(f'{name} 必须介于 {minimum} 和 {maximum}。')
    return float(value)


def checked_object(value,name):
    if not isinstance(value,dict):raise ValueError(f'{name} 必须是JSON对象。')
    return value


def clean_json(value):
    if isinstance(value,dict):return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean_json(v) for v in value]
    if isinstance(value,(np.bool_,)):return bool(value)
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(float,np.floating)):return float(value) if math.isfinite(value) else None
    if isinstance(value,(pd.Timestamp,)):return str(value.date())
    return value


def update_client(base,updates):
    checked_object(updates,'client')
    if set(updates)-CLIENT_FIELDS:raise ValueError('不支持的客户字段：'+', '.join(sorted(set(updates)-CLIENT_FIELDS)))
    c=copy.deepcopy(base);c.update(updates)
    for k in CLIENT_FIELDS:
        if k in ['cashflow_mode','reserve_from_expenses','budget_contribution_policy']:continue
        if c.get(k) is None and k in ['monthly_take_home_income_cad','other_monthly_expenses_cad','confirmed_monthly_contribution_cad']:continue
        number(c[k],k)
    if not isinstance(c['reserve_from_expenses'],bool):raise ValueError('reserve_from_expenses 必须是布尔值。')
    if c['financial_assets_cad']<=0:raise ValueError('金融资产必须大于0；贷款余额单独填写。')
    if not 0<c['risk_aversion_coefficient']<=100:raise ValueError('风险厌恶系数应大于0且不超过100。')
    if not 3<=c['baseline_horizon_years']<=10:raise ValueError('本项目投资期限为3至10年。')
    if c['cash_coverage_months']>24:raise ValueError('应急金覆盖月数不能超过24。')
    model.validate_client(c)
    c['minimum_cash_reserve_cad']=model.reserve_target(c)
    return c


def parse_scenario(value):
    if value is None:return None
    checked_object(value,'scenario')
    if set(value)-SCENARIO_FIELDS:raise ValueError('不支持的冲击字段：'+', '.join(sorted(set(value)-SCENARIO_FIELDS)))
    preset=value.get('preset','custom')
    if not isinstance(preset,str) or preset not in {*PRESETS,'custom'}:raise ValueError('未知的冲击情景。')
    s=copy.deepcopy(PRESETS.get(preset,{'preset':'custom','months':1,'apply_monthly_cashflow':False}))
    # Asset maps may partially override a preset. An explicit zero disables that asset shock.
    for k,v in value.items():
        if k in ['instant_returns','monthly_mean_shifts','client_updates']:
            checked_object(v,k);s.setdefault(k,{}).update(v)
        else:s[k]=v
    months=s.get('months',1)
    if isinstance(months,bool) or not isinstance(months,int) or not 1<=months<=120:raise ValueError('months 必须为1至120的整数。')
    if not isinstance(s['apply_monthly_cashflow'],bool):raise ValueError('apply_monthly_cashflow 必须为布尔值。')
    for key in ['one_off_inflow_cad','one_off_expense_cad','recovery_inflow_cad']:
        s[key]=number(s.get(key,0.),key)
    s['volatility_multiplier']=number(s.get('volatility_multiplier',1.),'volatility_multiplier',.01,20.)
    s['correlation_stress']=number(s.get('correlation_stress',0.),'correlation_stress',0.,1.)
    for key in ['instant_returns','monthly_mean_shifts']:
        values=checked_object(s.get(key,{}),key)
        if set(values)-set(model.ASSETS):raise ValueError('资产代码仅支持 '+', '.join(model.ASSETS))
        for asset,r in values.items():number(r,f'{key}.{asset}',-1.,5. if key=='instant_returns' else 1.)
        s[key]=values
    s.setdefault('client_updates',{})
    return s


class PortfolioService:
    def __init__(self,data_path=None,config_path=None):
        self.config=model.load_config(config_path or ROOT/'portfolio_improved_config.json')
        self.daily,self.monthly=model.core.load_data(data_path or model.DEFAULT_DATA)
        self.engine=model.ForecastEngine(self.daily,self.monthly,self.config)
        self.lock=threading.RLock();self.backtest_cache=OrderedDict()

    def metadata(self):
        return clean_json({'schema_version':'1.3','currency':'CAD','weight_and_return_unit':'decimal',
          'latest_market_data_date':str(self.daily.index[-1].date()),
          'earliest_forecast_signal_date':str(model.first_signal(self.engine,self.config).date()),
          'default_client':{k:v for k,v in self.config['client'].items() if k in CLIENT_FIELDS},
          'fixed_client_assumptions':{k:v for k,v in self.config['client'].items() if k not in CLIENT_FIELDS},
          'editable_client_fields':sorted(CLIENT_FIELDS),
          'universe_version':'final_2026_12_10',
          'asset_metadata':ASSET_METADATA,
          'base_sleeve_weights':self.config['overlay_assumptions']['base_sleeve_weights'],
          'universes':model.UNIVERSES,'strategies':model.STRATEGIES,'default_strategies':DEFAULT_STRATEGIES,
          'scenario_presets':PRESETS,
          'projection_endpoint':'POST /api/project',
          'contribution_policies':['all_surplus','confirmed_amount'],
          'dataset_status':{'active_file':'data/model_source.xlsx',
            'updated_universe_status':'final_declared_universes_active_prices_and_daily_returns_reconciled',
            'daily_returns_derived_from_adjusted_prices':True,
            'active_new_assets':['XUS','CGL.C','XEC'],
            'inactive_assets':['XSP','CGL','CMR','NGPE'],
            'active_etf_counts':{u:len(a) for u,a in model.UNIVERSES.items()},
            'cash_return_assumption':0.,'NGPE_included':False,
            'scheduled_cashflow_timing':'month_end_after_market_return',
            'remaining_documentation':'M2 to complete CGR/CIF source and distribution-adjustment provenance.'},
          'notes_cn':['数据截至2025-12-31，页面应显示历史数据日期。',
            '权重与收益用小数传输；页面显示百分比时乘100。金额单位为加元。',
            '税前年薪只作背景；预算模式另需税后月收入及其他月支出。',
            '期限作为客户信息与评估期限，本模型尚不根据期限单独改变配置。',
            '情景中的市场价格变化是人为假设，不是AI自动预测的新闻影响。',
            '确认投入金额以加元填写，实际投入不超过当月正结余；收入下降时自动减少或暂停。',
            '已按最终表启用U1三只ETF、U2八只ETF；XUS、CGL.C、XEC使用各自价格，CMR不属于本次投资范围。',
            'project给固定当前配置政策的历史重抽样估算，不是未来AI调仓回测或保证收益。',
            'calculate是配置和假设现金流路径；历史绩效改变时必须调用backtest。']})

    def _request(self,payload):
        checked_object(payload,'请求')
        if set(payload)-{'client','universe','strategies','asof_date','scenario'}:raise ValueError('请求包含未知字段。')
        universe=payload.get('universe','U2')
        if not isinstance(universe,str) or universe not in model.UNIVERSES:raise ValueError('universe 必须是U1或U2。')
        strategies=payload.get('strategies',DEFAULT_STRATEGIES)
        if not isinstance(strategies,list) or not 1<=len(strategies)<=5 or not all(isinstance(s,str) for s in strategies):raise ValueError('strategies 必须为1至5个策略名称组成的数组。')
        if len(set(strategies))!=len(strategies) or set(strategies)-set(model.STRATEGIES):raise ValueError('策略重复或名称不受支持。')
        date=payload.get('asof_date',str(self.daily.index[-1].date()))
        if not isinstance(date,str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}',date):raise ValueError('asof_date 应为YYYY-MM-DD。')
        requested=pd.Timestamp(date)
        if requested>self.daily.index[-1] or requested<self.daily.index[0]:raise ValueError('日期必须位于已提供历史数据范围内。')
        asof=self.daily.index[self.daily.index<=requested][-1]
        c=update_client(self.config['client'],payload.get('client',{}))
        self.engine.forecast(asof)  # Fails clearly if insufficient mature training labels.
        return universe,strategies,asof,c,parse_scenario(payload.get('scenario'))

    def _snapshot(self,values,assets,c,mu,cov):
        total=float(values.sum());weights=values/total if total>1e-8 else np.zeros_like(values)
        amounts={x:0. for x in model.ALL_ASSETS};ww=amounts.copy()
        for x,v,w in zip(assets+['CASH'],values,weights):amounts[x]=float(v);ww[x]=float(w)
        cin,cout=model.cashflow_budget(c)
        return {'portfolio_value_cad':total,'weights':ww,'amounts_cad':amounts,
          'cash_target_cad':model.reserve_target(c),'reserve_gap_cad':max(0.,model.reserve_target(c)-float(values[-1])),
          'estimated_annualized_volatility':float(np.sqrt(max(0.,weights[:-1]@cov@weights[:-1]))*np.sqrt(12)),
          'forecast_monthly_return_not_realized':float(weights[:-1]@mu),
          'client_monthly_contribution_cad':cin,'client_monthly_withdrawal_cad':cout}

    def _explain(self,snapshot,action,unfunded=0.):
        texts=[f"应急金目标为{snapshot['cash_target_cad']:,.0f}加元，当前现金为{snapshot['amounts_cad']['CASH']:,.0f}加元。"]
        if snapshot['reserve_gap_cad']>.005:texts.append('应急金尚未补足，后续结余应优先留作现金。')
        if action=='reserve_recovery_cap_sale':texts.append('暂停新增ETF买入，仅卖出超过单只ETF上限的部分。')
        elif action=='reserve_recovery_hold':texts.append('当前处于应急金恢复阶段，维持ETF持仓，不进行新增买入。')
        elif action=='skipped_no_trade_band':texts.append('目标权重变化较小，跳过交易以减少费用。')
        elif action=='executed':texts.append('按该策略的约束重新配置，并扣除实际模拟交易费。')
        if unfunded>.005:texts.append(f'仍有{unfunded:,.0f}加元支出无法由现有资产覆盖。')
        return ' '.join(texts)

    def calculate(self,payload):
        with self.lock:
            u,strategies,asof,client,scenario=self._request(payload)
            cfg=copy.deepcopy(self.config);cfg['client']=client
            assets=model.UNIVERSES[u];fee=cfg['implementation_assumptions']['transaction_cost_bps_per_etf_dollar_traded']/10000
            output={}
            for strategy in strategies:
                c=copy.deepcopy(client);target=model.reserve_target(c)
                mu,cov,_=self.engine.estimate(asof,assets,strategy)
                initial=np.r_[np.zeros(len(assets)),c['financial_assets_cad']]
                holdings,initial_fee,info=model.allocate(self.engine,cfg,asof,u,strategy,initial,c,target,apply_band=False)
                baseline=self._snapshot(holdings,assets,c,mu,cov)
                baseline.update(initial_trading_cost_cad=initial_fee,action=info['action'],
                    budget=model.budget_summary(c),
                    explanation_cn=self._explain(baseline,info['action']))
                path=[];depleted=holdings[-1]<target-.005
                if scenario is not None:
                    c=update_client(c,scenario['client_updates']);target=model.reserve_target(c)
                    shifted_mu=mu+np.array([scenario['monthly_mean_shifts'].get(x,0.) for x in assets])
                    sd=np.sqrt(np.maximum(np.diag(cov),1e-18));corr=cov/np.outer(sd,sd)
                    k=scenario['correlation_stress'];vm=scenario['volatility_multiplier']
                    shocked_cov=((1-k)*corr+k*np.ones_like(corr))*np.outer(sd*vm,sd*vm)
                    for month in range(1,scenario['months']+1):
                        before=float(holdings.sum());pre_weights=holdings/before if before>1e-8 else np.zeros_like(holdings)
                        shock=np.array([scenario['instant_returns'].get(x,0.) for x in assets]+[0.]) if month==1 else np.zeros_like(holdings)
                        holdings*=1+shock;market_change=float(holdings.sum())-before
                        contrib,expense=model.cashflow_budget(c) if scenario['apply_monthly_cashflow'] else (0.,0.)
                        one_in=scenario['one_off_inflow_cad'] if month==1 else 0.
                        one_out=scenario['one_off_expense_cad'] if month==1 else 0.
                        recovery=scenario['recovery_inflow_cad'] if month==1 else 0.
                        holdings[-1]+=contrib+one_in
                        holdings,withdrawal,unfunded,sale_fee=model.core.withdraw_funds(holdings,expense+one_out,fee)
                        holdings[-1]+=recovery
                        depleted=depleted or expense+one_out>0
                        if holdings[-1]>=target-.005:depleted=False
                        pre_rebalance=holdings.copy();floor=min(target,float(holdings[-1])) if depleted else target
                        holdings,reb_fee,info=model.allocate(self.engine,cfg,asof,u,strategy,holdings,c,floor,
                          recovery=depleted,mu_override=shifted_mu,cov_override=shocked_cov)
                        snapshot=self._snapshot(holdings,assets,c,shifted_mu,shocked_cov)
                        snapshot.update(month_index=month,before_value_cad=before,market_change_cad=market_change,
                          budget=model.budget_summary(c),
                          market_only_return=market_change/before if before>1e-8 else None,
                          contribution_cad=contrib+one_in+recovery,requested_withdrawal_cad=expense+one_out,
                          funded_withdrawal_cad=withdrawal,unfunded_expense_cad=unfunded,
                          emergency_sale_cost_cad=sale_fee,rebalancing_cost_cad=reb_fee,
                          action=info['action'],explanation_cn=self._explain(snapshot,info['action'],unfunded),
                          post_shock_pre_rebalance_amounts_cad={x:float(v) for x,v in zip(assets+['CASH'],pre_rebalance)},
                          weight_change_percentage_points={x:float(100*(w-b)) for x,w,b in zip(assets+['CASH'],holdings/max(float(holdings.sum()),1e-12),pre_weights)})
                        expected=before+market_change+contrib+one_in+recovery-withdrawal-sale_fee-reb_fee
                        if abs(snapshot['portfolio_value_cad']-expected)>1e-4:raise AssertionError('Scenario accounting mismatch.')
                        path.append(snapshot)
                output[strategy]={'baseline':baseline,'scenario_path':path,'after_scenario':path[-1] if path else None}
            fields=['financial_assets_cad','student_loan_balance_cad','essential_monthly_expenses_cad','cash_coverage_months',
                    'minimum_cash_reserve_cad','risk_aversion_coefficient','cashflow_mode','monthly_contribution_cad',
                    'monthly_withdrawal_cad','monthly_take_home_income_cad','other_monthly_expenses_cad']
            fields+=['budget_contribution_policy','confirmed_monthly_contribution_cad']
            same=all(client.get(k)==self.config['client'].get(k) for k in fields) and asof==self.daily.index[-1]
            return clean_json({'schema_version':'1.3','universe':u,'asof_date':str(asof.date()),'currency':'CAD',
              'client_inputs_used':client,'initial_net_wealth_cad':client['financial_assets_cad']-client['student_loan_balance_cad'],
              'budget':model.budget_summary(client),
              'scenario_assumptions_used':scenario,'results':output,
              'explanation_type':'deterministic_rules_not_external_LLM',
              'saved_historical_reference_inputs_match':same,
              'notes_cn':['历史数据日期与假设情景必须分别标注。',
                '确认投入指每月计划金额；实际按当前正结余封顶。未转入的结余属于账户外储蓄。',
                '冲击先作用于原持仓，随后才处理现金流和调仓。',
                '多月路径仅重复给定现金流，市场价格冲击只在第1个月发生；后续市场收益设为0，风险及预测假设固定，不是未来收益预测。',
                '税前年薪不自动换算税后收入。改变税后收入会改变预算；需开启情景的月度现金流才能让未来结余进入账户。',
                '客户参数变更后的历史绩效应调用run_backtest或/api/backtest，不复用旧客户曲线。',
                '3至10年期限暂不单独改变目标权重；贷款未来余额没有单独建模。']})

    def run_backtest(self,payload):
        checked_object(payload,'请求')
        if payload.get('scenario') is not None:raise ValueError('历史回测不包含未来假设冲击；请将scenario移除。')
        with self.lock:u,strategies,asof,c,_=self._request(payload)
        key=json.dumps({'client':c,'universe':u,'strategies':strategies,'asof':str(asof)},sort_keys=True)
        with self.lock:
            if key in self.backtest_cache:
                self.backtest_cache.move_to_end(key);return copy.deepcopy(self.backtest_cache[key])
        cfg=copy.deepcopy(self.config);cfg['client']=c
        daily=self.daily.loc[:asof].copy();monthly=self.monthly.loc[:asof].copy()
        engine=model.ForecastEngine(daily,monthly,cfg)
        start=time.perf_counter()
        with tempfile.TemporaryDirectory(prefix='portfolio_web_') as work:
            history,metrics=model.backtest(engine,cfg,Path(work))
        metrics=metrics[(metrics.universe==u)&metrics.strategy.isin(strategies)]
        curves={}
        for strategy in strategies:
            g=history[(history.universe==u)&history.strategy.eq(strategy)].copy()
            g['growth_of_one']=(1+g.daily_net_return).cumprod()
            curves[strategy]=g[['date','growth_of_one','drawdown','portfolio_value_cad','cash_balance_cad',
                               'external_cashflow_cad','transaction_cost_cad','reserve_gap_cad']].to_dict('records')
        result=clean_json({'schema_version':'1.3','universe':u,'asof_date':str(asof.date()),'currency':'CAD',
           'client_inputs_used':c,'metrics':metrics.to_dict('records'),'equity_curves':curves,
           'compute_seconds':time.perf_counter()-start,'scenario_included':False,
           'evaluation_status':'development_comparison_not_fresh_independent_test',
           'notes_cn':['曲线已按本次客户输入重新计算，所有策略使用相同现金流与费用。',
             'growth_of_one使用扣费后、调整外部现金流的收益；账户金额不能直接当成投资收益。',
             '该历史期间已被用于模型开发，不是全新独立测试。']})
        with self.lock:
            self.backtest_cache[key]=copy.deepcopy(result)
            while len(self.backtest_cache)>8:self.backtest_cache.popitem(last=False)
        return result

    def project(self,payload):
        from portfolio_projection import project_account
        with self.lock:
            return project_account(self,payload)
