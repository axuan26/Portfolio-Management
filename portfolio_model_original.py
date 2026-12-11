#!/usr/bin/env python3
"""Member 3 AI portfolio model. Real supplied ETF data; no data downloads.

Quick start (put the supplied workbook beside this file):
    python portfolio_model.py --stage baseline
    python portfolio_model.py --stage all
Dependencies: numpy pandas scipy scikit-learn matplotlib openpyxl.
Default client values are from Fin_Econ_Project_Client_Portrait_Revised.docx.
Model/implementation assumptions are separately listed in DEFAULT_CONFIG.
This is an academic historical experiment, not a live investment service.
"""
from __future__ import annotations
import argparse
import copy
import json
import platform
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.covariance import LedoitWolf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ASSETS = ['XIC','XSP','XFH','XBB','CGL']
UNIVERSES = {'U1':['XIC','XSP','XFH','XBB'], 'U2':ASSETS.copy()}
ALL_ASSETS = ASSETS+['CASH']
DEFAULT_CONFIG = {
 'client': {
  'financial_assets_cad':20100.0, 'student_loan_balance_cad':25000.0,
  'essential_monthly_expenses_cad':2500.0, 'cash_coverage_months':4,
  'minimum_cash_reserve_cad':10000.0, 'monthly_contribution_cad':0.0,
  'monthly_withdrawal_cad':0.0, 'risk_aversion_coefficient':5.0,
  'utility_function':'mean_variance_of_portfolio_simple_return',
  'baseline_horizon_years':5, 'horizon_sensitivity_years':[3,5,10]},
 'implementation_assumptions': {
  'forecast_model':'StandardScaler + Ridge, separate model per ETF',
  'ridge_alpha':10.0, 'feature_lookback_months':12,
  'minimum_training_months':36, 'maximum_training_months':60,
  'historical_mean_months':36, 'covariance_daily_observations':756,
  'minimum_covariance_daily_observations':252,
  'trading_days_per_month':21, 'maximum_single_etf_weight':0.30,
  'transaction_cost_bps_per_etf_dollar_traded':10.0,
  'allow_short_selling':False, 'allow_leverage':False,
  'cash_nominal_return':0.0,
  'execution':'signal at prior close; execute at next trading-day close',
  'risk_trigger_annual_volatility':0.15,
  'risk_trigger_drawdown':0.10, 'risk_trigger_cooldown_trading_days':5,
  'backtest_requested_start':'2019-01-01',
  'projection_paths':1000, 'projection_block_months':3,
  'random_seed':9536},
 'provenance':{
  'client':'Revised client portrait supplied by member 1; illustrative client, not measured personal facts',
  'market_data':'ETF_Data_CAD_Hedged(1).xlsx supplied by member 2; Yahoo adjusted-close CAD returns, through 2025',
  'implementation':'Caps, costs, model settings and risk thresholds are provisional research choices, not member-1 facts',
  'horizon':'3/5/10 years change projection length. No unsupported automatic change to A or one-period utility weights.',
  'debt':'Loan used for initial net-wealth disclosure. Ordinary debt payments included once in essentials and paid outside baseline portfolio.',
  'cash':'Fixed CAD target, not a permanent 49.75% floor. Emergency depletion is permitted and tracked.'}}


def save_json(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def load_config(path=None):
    cfg=copy.deepcopy(DEFAULT_CONFIG)
    if path:
        overrides=json.loads(Path(path).read_text(encoding='utf-8-sig'))
        for section, vals in overrides.items():
            if section not in cfg: raise ValueError(f'Unknown config section: {section}')
            cfg[section].update(vals)
    c=cfg['client']; a=cfg['implementation_assumptions']
    for k in ['financial_assets_cad','student_loan_balance_cad','essential_monthly_expenses_cad',
              'minimum_cash_reserve_cad','monthly_contribution_cad','monthly_withdrawal_cad']:
        if not np.isfinite(c[k]) or c[k]<0: raise ValueError(f'Invalid client value: {k}')
    if c['financial_assets_cad']<=0 or c['risk_aversion_coefficient']<=0:
        raise ValueError('Positive financial assets and risk aversion are required.')
    if c['utility_function']!='mean_variance_of_portfolio_simple_return':
        raise ValueError('This implementation supports the revised mean-variance utility only.')
    if c['minimum_cash_reserve_cad']>c['financial_assets_cad']:
        warnings.warn('Assets below reserve target: use all available funds as cash and disclose reserve gap.')
    if not 0<a['maximum_single_etf_weight']<=1:raise ValueError('ETF cap must be in (0,1].')
    if not 0<=a['transaction_cost_bps_per_etf_dollar_traded']<1000:raise ValueError('Invalid cost rate.')
    if a['allow_short_selling'] or a['allow_leverage']:raise ValueError('Only long-only, unlevered portfolios supported.')
    if a['cash_nominal_return']!=0:raise ValueError('Supplied data assume zero cash return; update data and method together.')
    return cfg


def load_data(path):
    """Read source workbook without changing it, or a CSV with daily simple CAD returns."""
    path=Path(path)
    if path.suffix.lower() in {'.xlsx','.xlsm'}:
        daily=pd.read_excel(path,sheet_name='returns_daily_cad',engine='openpyxl')
        monthly=pd.read_excel(path,sheet_name='returns_monthly_cad',engine='openpyxl')
    else:
        daily=pd.read_csv(path)
        monthly=None
    def clean(frame):
        if not {'date',*ALL_ASSETS}<=set(frame.columns):raise ValueError('Missing date or ETF/CASH columns.')
        dates=pd.to_datetime(frame.pop('date'),errors='raise')
        if dates.duplicated().any() or not dates.is_monotonic_increasing:raise ValueError('Dates must be sorted and unique.')
        frame.index=dates
        frame=frame[ALL_ASSETS].apply(pd.to_numeric,errors='raise').astype(float)
        if not np.isfinite(frame.values).all() or (frame.values < -1).any():raise ValueError('Invalid/missing simple returns.')
        if not (frame.CASH==0).all():raise ValueError('Expected the supplied zero-return CASH series.')
        return frame
    daily=clean(daily)
    # The first month of the supplied daily file is partial; never label it a full month.
    derived=(1+daily).groupby(daily.index.to_period('M')).prod()-1
    dates=daily.groupby(daily.index.to_period('M')).apply(lambda x:x.index[-1])
    derived.index=pd.DatetimeIndex(dates.values)
    derived=derived.iloc[1:]
    if monthly is None:monthly=derived
    else:
        monthly=clean(monthly)
        if not monthly.index.equals(derived.index) or not np.allclose(monthly.values,derived.values,atol=1e-10):
            raise ValueError('Monthly returns do not reconcile to complete daily return months.')
    if len(monthly)<48:raise ValueError('Insufficient history for current training settings.')
    return daily,monthly


def build_features(monthly):
    features={}
    for asset in ASSETS:
        r=monthly[asset]
        features[asset]=pd.DataFrame({
          'return_1m':r,
          'return_3m':(1+r).rolling(3).apply(np.prod,raw=True)-1,
          'return_12m':(1+r).rolling(12).apply(np.prod,raw=True)-1,
          'monthly_volatility_12m':r.rolling(12).std(ddof=1)})
    return features


class ForecastEngine:
    def __init__(self,daily,monthly,cfg):
        self.daily=daily;self.monthly=monthly;self.cfg=cfg
        self.features=build_features(monthly);self.cache={}

    def forecast(self,asof):
        """Fit only labels fully observed by asof. Preprocessing fitted inside training pipeline."""
        asof=pd.Timestamp(asof)
        available=self.monthly.index[self.monthly.index<=asof]
        if not len(available):raise ValueError('No complete month known at signal date.')
        feature_date=available[-1]
        if feature_date in self.cache:return self.cache[feature_date]
        a=self.cfg['implementation_assumptions']; result={};audit=[]
        known_months=self.monthly.loc[:feature_date]
        for asset in ASSETS:
            x=self.features[asset]
            target=self.monthly[asset].shift(-1)
            label_date=pd.Series(self.monthly.index,index=self.monthly.index).shift(-1)
            mask=x.notna().all(axis=1)&target.notna()&(label_date<=feature_date)
            train_x=x.loc[mask].tail(a['maximum_training_months'])
            if len(train_x)<a['minimum_training_months']:
                raise ValueError(f'Need {a["minimum_training_months"]} mature training pairs at {feature_date.date()}.')
            train_y=target.loc[train_x.index]
            model=make_pipeline(StandardScaler(),Ridge(alpha=a['ridge_alpha'],solver='svd'))
            model.fit(train_x,train_y)
            prediction=float(model.predict(x.loc[[feature_date]])[0])
            hist=float(known_months[asset].tail(a['historical_mean_months']).mean())
            result[asset]={'AI_Ridge':prediction,'Markowitz':hist}
            last_label=pd.Timestamp(label_date.loc[train_x.index].max())
            assert last_label<=asof
            audit.append({'asset':asset,'feature_date':feature_date.date().isoformat(),
              'last_training_feature_date':train_x.index[-1].date().isoformat(),
              'last_training_label_date':last_label.date().isoformat(),
              'training_observations':len(train_x),'predicted_next_month_return':prediction,
              'historical_mean_monthly_return':hist})
        output=(result,audit);self.cache[feature_date]=output;return output

    def estimate(self,asof,assets,strategy):
        forecasts,audit=self.forecast(asof)
        a=self.cfg['implementation_assumptions']
        window=self.daily.loc[:pd.Timestamp(asof),assets].tail(a['covariance_daily_observations'])
        if len(window)<a['minimum_covariance_daily_observations']:raise ValueError('Insufficient past daily risk data.')
        cov=LedoitWolf().fit(window.to_numpy()).covariance_*a['trading_days_per_month']
        mu=np.array([forecasts[x][strategy] for x in assets])
        return mu,cov,audit


def trade_values(q,holdings,cost_rate):
    """Self-financing trade: q are POST-COST risky weights; cash is remainder.
    Costs apply once to absolute ETF dollars traded (no separate cash-side fee).
    """
    total=float(holdings.sum());old=np.asarray(holdings[:-1]);cost=0.0
    for _ in range(50):
        new_cost=cost_rate*float(np.abs(q*(total-cost)-old).sum())
        if abs(new_cost-cost)<1e-9:
            cost=new_cost;break
        cost=new_cost
    nav=total-cost
    values=np.r_[q*nav,(1-float(q.sum()))*nav]
    return values,float(cost)


def optimize_weights(mu,cov,holdings,A,cash_floor,cap,cost_rate):
    """Convex mean-variance program with explicit absolute-trade variables.

    y = post-trade ETF dollars / PRE-trade NAV; u >= abs(y - old dollars/NAV).
    Next-period net return has mean y@mu - fee*sum(u), variance y@cov@y.
    Cash and individual ETF caps are enforced AFTER transaction costs.
    """
    holdings=np.asarray(holdings,dtype=float);total=float(holdings.sum());n=len(mu)
    if total<=1e-8:return holdings.copy(),0.0,{'solver':'empty_account','requested_floor':cash_floor,'feasible_floor':0.0}
    old=holdings[:-1]/total
    liquidatable=total-cost_rate*float(holdings[:-1].sum())
    floor=min(float(cash_floor),max(0.0,liquidatable))
    cov=(cov+cov.T)/2
    if np.linalg.eigvalsh(cov).min() < -1e-10:raise ValueError('Risk covariance is not PSD.')
    def objective(z):
        y=z[:n];u=z[n:]
        return 1e4*(0.5*A*float(y@cov@y)-float(mu@y)+cost_rate*float(u.sum()))
    def gradient(z):
        return 1e4*np.r_[A*cov@z[:n]-mu,np.full(n,cost_rate)]
    matrix=[];lower=[]
    matrix.append(np.r_[-np.ones(n),-np.full(n,cost_rate)])
    lower.append(-(1-floor/total))
    for i in range(n):
        row=np.zeros(2*n);row[i]=-1;row[n+i]=1
        matrix.append(row);lower.append(-old[i])
        row=np.zeros(2*n);row[i]=1;row[n+i]=1
        matrix.append(row);lower.append(old[i])
        row=np.r_[np.zeros(n),-np.full(n,cap*cost_rate)];row[i]=-1
        matrix.append(row);lower.append(-cap)
    matrix=np.array(matrix);lower=np.array(lower)
    constraints=[{'type':'ineq','fun':lambda z:matrix@z-lower,'jac':lambda z:matrix}]
    initial=np.r_[np.zeros(n),old]
    best=None;messages=[]
    for ftol in [1e-9,1e-7]:
        result=minimize(objective,initial,jac=gradient,method='SLSQP',bounds=[(0,1)]*n+[(0,2)]*n,
                        constraints=constraints,options={'maxiter':600,'ftol':ftol})
        messages.append(str(result.message))
        if result.success and np.min(matrix@result.x-lower)>=-1e-7:
            best=result;break
    if best is None:raise RuntimeError('Convex allocation failed: '+'; '.join(messages))
    values_risky=best.x[:n]*total
    cost=cost_rate*float(np.abs(values_risky-holdings[:-1]).sum())
    cash=total-float(values_risky.sum())-cost
    values=np.r_[values_risky,cash]
    if cash<floor-0.005 or values.min() < -0.005:raise AssertionError('Cash/budget violation.')
    if np.max(values_risky/(total-cost))>cap+1e-7:raise AssertionError('Post-cost cap violation.')
    if abs(values.sum()+cost-total)>1e-5:raise AssertionError('Trade does not reconcile.')
    return values,float(cost),{'solver':'convex_SLSQP_success','requested_floor':float(cash_floor),'feasible_floor':floor}


def baseline(engine,cfg,out):
    asof=engine.monthly.index[-1]; c=cfg['client'];a=cfg['implementation_assumptions'];rows=[];forecasts=[]
    for universe,assets in UNIVERSES.items():
        for strategy in ['AI_Ridge','Markowitz']:
            mu,cov,audit=engine.estimate(asof,assets,strategy)
            h=np.r_[np.zeros(len(assets)),c['financial_assets_cad']]
            vals,cost,info=optimize_weights(mu,cov,h,c['risk_aversion_coefficient'],
                         c['minimum_cash_reserve_cad'],a['maximum_single_etf_weight'],
                         a['transaction_cost_bps_per_etf_dollar_traded']/10000)
            for asset,value in zip(assets+['CASH'],vals):
                rows.append({'asof_date':asof.date().isoformat(),'universe':universe,'strategy':strategy,
                 'asset':asset,'weight':value/vals.sum(),'amount_cad':value,
                 'initial_trading_cost_cad':cost,'portfolio_value_after_cost_cad':vals.sum(),
                 'cash_reserve_target_cad':c['minimum_cash_reserve_cad']})
            for item in audit:
                if strategy=='AI_Ridge' and universe=='U2':forecasts.append(item)
    frame=pd.DataFrame(rows);frame.to_csv(out/'baseline_allocations.csv',index=False)
    pd.DataFrame(forecasts).to_csv(out/'forecast_audit_latest.csv',index=False)
    return frame


def backtest(engine,cfg,out):
    """Signals at a close, trades at NEXT trading close; no return credited retroactively."""
    c=cfg['client'];a=cfg['implementation_assumptions'];fee=a['transaction_cost_bps_per_etf_dollar_traded']/10000
    month_first=engine.daily.groupby(engine.daily.index.to_period('M')).apply(lambda x:x.index[0])
    starts={pd.Timestamp(x) for x in month_first.values}
    # Determine a common first signal with enough mature training observations.
    valid=[]
    for day in engine.monthly.index[:-1]:
        if day<pd.Timestamp(a['backtest_requested_start'])-pd.offsets.MonthEnd(1):continue
        try:engine.forecast(day);valid.append(day)
        except ValueError:continue
    if not valid:raise ValueError('No eligible common backtest start.')
    first_signal=valid[0]
    eligible=engine.daily.index[engine.daily.index>first_signal]
    start=eligible[0]
    rows=[];alloc=[];trades=[];hold_rows=[]
    for universe,assets in UNIVERSES.items():
      for strategy in ['AI_Ridge','Markowitz']:
        h=np.r_[np.zeros(len(assets)),c['financial_assets_cad']]
        peak=float(h.sum());pending=None;last_rebalance=-10000;daily_rets=[];reserve_depleted=False
        local=[]
        for counter,day in enumerate(eligible):
            if day.month!=eligible[max(counter-1,0)].month or counter==0:
                # The previous trading close was the previous month's final close.
                previous_days=engine.daily.index[engine.daily.index<day]
                signal=previous_days[-1]
                pending={'signal':signal,'reason':'monthly'}
            before=float(h.sum()); r=engine.daily.loc[day,assets+['CASH']].to_numpy()
            h=h*(1+r);flow=0.0;withdrawn=0.0;flow_cost=0.0;unfunded=0.0
            if day in starts:
                contribution=c['monthly_contribution_cad'];h[-1]+=contribution;flow+=contribution
                if h[-1]>=c['minimum_cash_reserve_cad']-1e-6:reserve_depleted=False
                if c['monthly_withdrawal_cad']>0:
                    h,withdrawn,unfunded,flow_cost=withdraw_funds(h,c['monthly_withdrawal_cad'],fee)
                    flow-=withdrawn;reserve_depleted=True
            cost=flow_cost;reason='';signal_str='';requested_floor=0.0
            if pending is not None:
                signal=pending['signal']; reason=pending['reason'];signal_str=signal.date().isoformat()
                assert signal<day
                mu,cov,audit=engine.estimate(signal,assets,strategy)
                floor=min(c['minimum_cash_reserve_cad'],h[-1]) if reserve_depleted else c['minimum_cash_reserve_cad']
                requested_floor=floor
                old=h.copy()
                h,reb_cost,info=optimize_weights(mu,cov,h,c['risk_aversion_coefficient'],floor,
                                                a['maximum_single_etf_weight'],fee)
                cost+=reb_cost;last_rebalance=counter;pending=None
                for asset,val in zip(assets+['CASH'],h):
                    alloc.append({'universe':universe,'strategy':strategy,'decision_date':signal_str,
                      'execution_date':day.date().isoformat(),'reason':reason,'asset':asset,
                      'target_weight':val/h.sum() if h.sum()>0 else 0,'target_amount_cad':val,
                      'cash_floor_cad':floor,'trading_cost_cad':reb_cost})
                for j,asset in enumerate(assets):
                    delta=h[j]-old[j]
                    if abs(delta)>1e-6:trades.append({'universe':universe,'strategy':strategy,
                      'decision_date':signal_str,'execution_date':day.date().isoformat(),'asset':asset,
                      'trade_amount_cad':delta,'cost_cad':fee*abs(delta)})
            value=float(h.sum());net_return=(value-flow)/before-1 if before>0 else 0
            daily_rets.append(net_return);peak=max(peak,value);dd=value/peak-1 if peak>0 else 0
            vol=float(np.std(daily_rets[-21:],ddof=1)*np.sqrt(252)) if len(daily_rets)>=21 else 0
            # Observe today's close; earliest allowed risk-trigger trade is tomorrow's close.
            trigger=(vol>a['risk_trigger_annual_volatility'] or dd<-a['risk_trigger_drawdown'])
            if trigger and counter-last_rebalance>=a['risk_trigger_cooldown_trading_days']:
                pending={'signal':day,'reason':'risk_trigger'}
            reserve_gap=max(0,c['minimum_cash_reserve_cad']-h[-1])
            local.append({'universe':universe,'strategy':strategy,'date':day.date().isoformat(),
              'portfolio_value_cad':value,'daily_net_return':net_return,'external_cashflow_cad':flow,
              'transaction_cost_cad':cost,'cash_balance_cad':h[-1],'reserve_gap_cad':reserve_gap,
              'unfunded_withdrawal_cad':unfunded,'drawdown':dd,'trailing_annual_volatility':vol,
              'rebalance_reason':reason,'signal_date':signal_str})
            if reason or day in engine.monthly.index:
                for asset,val in zip(assets+['CASH'],h):
                    hold_rows.append({'universe':universe,'strategy':strategy,'date':day.date().isoformat(),
                                      'asset':asset,'value_cad':val,'weight':val/value if value>0 else 0})
            if h.min()<-1e-4:raise AssertionError('Negative holdings.')
        rows.extend(local)
    history=pd.DataFrame(rows);history.to_csv(out/'portfolio_history.csv',index=False)
    pd.DataFrame(alloc).to_csv(out/'allocation_targets.csv',index=False)
    pd.DataFrame(trades).to_csv(out/'trades.csv',index=False)
    pd.DataFrame(hold_rows).to_csv(out/'holdings.csv',index=False)
    history.loc[history.date.between('2020-02-01','2020-06-30')].to_csv(out/'covid_2020_historical_window.csv',index=False)
    metrics=[]
    for (universe,strategy),g in history.groupby(['universe','strategy']):
        rr=g.daily_net_return.to_numpy();n=len(rr);growth=float(np.prod(1+rr));vol=np.std(rr,ddof=1)*np.sqrt(252)
        curve=np.r_[1,np.cumprod(1+rr)];maxdd=float((curve/np.maximum.accumulate(curve)-1).min())
        metrics.append({'universe':universe,'strategy':strategy,'first_trade_date':g.date.iloc[0],
          'last_date':g.date.iloc[-1],'trading_days':n,'net_total_return':growth-1,
          'annualized_return':growth**(252/n)-1,'annualized_volatility':vol,
          'sharpe_using_zero_cash_return':float(np.mean(rr)*252/vol) if vol>1e-12 else None,
          'maximum_drawdown':maxdd,'ending_portfolio_value_cad':float(g.portfolio_value_cad.iloc[-1]),
          'total_trading_cost_cad':float(g.transaction_cost_cad.sum()),
          'rebalances':int(g.rebalance_reason.ne('').sum()),
          'risk_trigger_rebalances':int(g.rebalance_reason.eq('risk_trigger').sum()),
          'maximum_reserve_gap_cad':float(g.reserve_gap_cad.max())})
    met=pd.DataFrame(metrics);met.to_csv(out/'backtest_metrics.csv',index=False)
    return history,met


def withdraw_funds(holdings,requested,fee):
    """Spend CASH first; sell only ETFs needed to fund uncovered expense, net of fees."""
    h=holdings.copy();take_cash=min(requested,h[-1]);h[-1]-=take_cash
    remaining=max(0,requested-take_cash);risky=float(h[:-1].sum());cost=0.0;net_sale=0.0
    if remaining>0 and risky>0:
        gross_sale=min(risky,remaining/(1-fee));cost=gross_sale*fee;net_sale=gross_sale-cost
        h[:-1]*=(1-gross_sale/risky)
    actual=take_cash+net_sale
    return h,float(actual),max(0,float(requested-actual)),float(cost)


DEFAULT_SCENARIOS=[
 {'name':'AI_expectations_rise','instant_returns':{'XIC':0.03,'XSP':0.10,'XFH':0.04},
  'monthly_mean_shifts':{'XIC':0.002,'XSP':0.004,'XFH':0.002},'volatility_multiplier':1.15,'correlation_stress':0.10},
 {'name':'AI_correction','instant_returns':{'XIC':-0.10,'XSP':-0.25,'XFH':-0.12,'XBB':0.02,'CGL':0.05},
  'monthly_mean_shifts':{'XIC':-0.003,'XSP':-0.006,'XFH':-0.003},'volatility_multiplier':1.8,'correlation_stress':0.25},
 {'name':'Geopolitical_crisis','instant_returns':{'XIC':-0.20,'XSP':-0.25,'XFH':-0.22,'XBB':-0.08,'CGL':0.10},
  'monthly_mean_shifts':{'XIC':-0.004,'XSP':-0.005,'XFH':-0.004,'XBB':-0.001,'CGL':0.002},
  'volatility_multiplier':2.0,'correlation_stress':0.30},
 {'name':'Lottery_windfall','contribution_cad':20000.0},
 {'name':'One_month_income_surplus','contribution_cad':500.0},
 {'name':'Uninsured_accident','emergency_withdrawal_cad':15000.0},
 {'name':'One_month_unemployment','available_income_for_essentials_cad':0.0},
 {'name':'Income_recovers_after_emergency','emergency_withdrawal_cad':2500.0,'future_surplus_cad':1000.0}
]


def scenario_rebalance(engine,cfg,universe,strategy,initial_holdings,scenario,asof=None):
    """One shock AFTER initial holdings. Scenario assumptions are explicit external inputs.
    No claim that Ridge learns news effects. Original losses are booked before trading.
    """
    c=cfg['client'];a=cfg['implementation_assumptions'];assets=UNIVERSES[universe]
    fee=a['transaction_cost_bps_per_etf_dollar_traded']/10000
    mu,cov,audit=engine.estimate(asof or engine.monthly.index[-1],assets,strategy)
    h=initial_holdings.copy();before=float(h.sum());before_w=h/before if before>0 else np.zeros_like(h)
    depleted_before=bool(scenario.get('reserve_depleted_before', h[-1]<c['minimum_cash_reserve_cad']-0.005))
    instant=np.array([scenario.get('instant_returns',{}).get(x,0.0) for x in assets]+[0.0])
    if (instant < -1).any():raise ValueError('Shock return below -100%.')
    h*=1+instant;market_loss=before-float(h.sum())
    contribution=float(scenario.get('contribution_cad',0));h[-1]+=contribution
    requested=float(scenario.get('emergency_withdrawal_cad',0))
    if 'available_income_for_essentials_cad' in scenario:
        requested+=max(0,c['essential_monthly_expenses_cad']-scenario['available_income_for_essentials_cad'])
    h,withdrawal,shortfall,sale_cost=withdraw_funds(h,requested,fee)
    emergency=requested>0 or depleted_before
    # Future surplus is routed first to replenishing the cash reserve.
    surplus=float(scenario.get('future_surplus_cad',0));h[-1]+=surplus
    target=float(scenario.get('cash_target_cad',c['minimum_cash_reserve_cad']))
    if h[-1]>=target-0.005:emergency=False
    floor=min(target,h[-1]) if emergency else target
    effective_floor=float(floor)
    post_shock_before_rebal=h.copy()
    shift=np.array([scenario.get('monthly_mean_shifts',{}).get(x,0) for x in assets]);mu=mu+shift
    vm=float(scenario.get('volatility_multiplier',1));k=float(scenario.get('correlation_stress',0))
    if vm<=0 or not 0<=k<=1:raise ValueError('Invalid scenario volatility/correlation assumptions.')
    sd=np.sqrt(np.maximum(np.diag(cov),1e-18));corr=cov/np.outer(sd,sd)
    stressed_corr=(1-k)*corr+k*np.ones_like(corr)
    cov=stressed_corr*np.outer(sd*vm,sd*vm)
    result,cost,info=optimize_weights(mu,cov,h,c['risk_aversion_coefficient'],floor,a['maximum_single_etf_weight'],fee)
    after=float(result.sum());weights=result/after if after>0 else np.zeros_like(result)
    expected=float(weights[:-1]@mu);risk=float(np.sqrt(weights[:-1]@cov@weights[:-1])*np.sqrt(12))
    common={'scenario':scenario['name'],'scenario_type':'illustrative_assumptions_not_forecasts',
      'universe':universe,'strategy':strategy,'asof_date':str(pd.Timestamp(asof or engine.monthly.index[-1]).date()),
      'before_value_cad':before,'market_loss_cad':market_loss,'contribution_cad':contribution+surplus,
      'requested_withdrawal_cad':requested,'funded_withdrawal_cad':withdrawal,'unfunded_expense_cad':shortfall,
      'emergency_sale_cost_cad':sale_cost,'rebalancing_cost_cad':cost,'after_value_cad':after,
      'cash_target_cad':target,'effective_cash_floor_cad':effective_floor,
      'cash_after_rebalance_cad':float(result[-1]),'reserve_gap_cad':max(0,target-result[-1]),
      'expected_monthly_return_after':expected,'estimated_annual_volatility_after':risk,
      'volatility_multiplier':vm,'correlation_stress':k,
      'reserve_depleted_after':bool(result[-1]<target-0.005)}
    assert abs(after-(before-market_loss+contribution+surplus-withdrawal-sale_cost-cost))<1e-4
    detail=[{**common,'asset':asset,'before_weight':bw,'after_weight':aw,
             'weight_change_percentage_points':(aw-bw)*100,'after_amount_cad':v,
             'post_shock_pre_rebalance_amount_cad':pv}
            for asset,bw,aw,v,pv in zip(assets+['CASH'],before_w,weights,result,post_shock_before_rebal)]
    return common,detail


def run_scenarios(engine,cfg,base,out,scenario_path=None):
    scenarios=json.loads(Path(scenario_path).read_text(encoding='utf-8-sig')) if scenario_path else DEFAULT_SCENARIOS
    summary=[];details=[]
    for universe,assets in UNIVERSES.items():
      for strategy in ['AI_Ridge','Markowitz']:
        g=base[(base.universe==universe)&(base.strategy==strategy)].set_index('asset')
        h=g.loc[assets+['CASH'],'amount_cad'].to_numpy()
        for scenario in scenarios:
            s,d=scenario_rebalance(engine,cfg,universe,strategy,h,scenario)
            summary.append(s);details.extend(d)
    pd.DataFrame(summary).to_csv(out/'scenario_summary.csv',index=False)
    pd.DataFrame(details).to_csv(out/'scenario_weights.csv',index=False)
    save_json(out/'scenario_assumptions_used.json',scenarios)
    return pd.DataFrame(summary)


def sensitivity(engine,cfg,out):
    rows=[];asof=engine.monthly.index[-1];a=cfg['implementation_assumptions'];c=cfg['client']
    cases=[('risk_aversion',v,c['financial_assets_cad'],c['minimum_cash_reserve_cad'],v) for v in [3,5,10]]
    cases += [('initial_financial_assets',v,v,c['minimum_cash_reserve_cad'],c['risk_aversion_coefficient']) for v in [15000,20100,25200]]
    cases += [('cash_coverage_months',v,c['financial_assets_cad'],2500*v,c['risk_aversion_coefficient']) for v in [3,4,5]]
    for universe,assets in UNIVERSES.items():
      mu,cov,_=engine.estimate(asof,assets,'AI_Ridge')
      for variable,v,capital,reserve,A in cases:
        h=np.r_[np.zeros(len(assets)),capital]
        values,cost,_=optimize_weights(mu,cov,h,A,reserve,a['maximum_single_etf_weight'],a['transaction_cost_bps_per_etf_dollar_traded']/10000)
        for asset,val in zip(assets+['CASH'],values):
          rows.append({'universe':universe,'strategy':'AI_Ridge','changed_parameter':variable,'parameter_value':v,
            'financial_assets_cad':capital,'reserve_cad':reserve,'A':A,'asset':asset,
            'weight':val/values.sum(),'amount_cad':val})
    pd.DataFrame(rows).to_csv(out/'sensitivity_allocations.csv',index=False)


def project_horizons(engine,cfg,base,out):
    """Illustrative 3/5/10y joint block bootstrap, FIXED latest target policy.
    Not a 10y OOS test, not a dynamically retrained future AI forecast.
    Same historical joint return paths used for all strategies/universes.
    Fixed policy is rebalanced monthly subject to a CAD reserve target and costs.
    """
    c=cfg['client'];a=cfg['implementation_assumptions'];n=int(a['projection_paths']);rng=np.random.default_rng(a['random_seed'])
    max_months=int(max(c['horizon_sensitivity_years'])*12);block=int(a['projection_block_months'])
    source=engine.monthly[ASSETS].to_numpy();blocks=rng.integers(0,len(source),(n,int(np.ceil(max_months/block))))
    ix=(blocks[:,:,None]+np.arange(block)[None,None,:])%len(source)
    paths=source[ix.reshape(n,-1)[:,:max_months]];summaries=[];fee=a['transaction_cost_bps_per_etf_dollar_traded']/10000
    for universe,assets in UNIVERSES.items():
      col=[ASSETS.index(x) for x in assets]
      for strategy in ['AI_Ridge','Markowitz']:
        g=base[(base.universe==universe)&(base.strategy==strategy)].set_index('asset')
        initial=g.loc[assets+['CASH'],'amount_cad'].to_numpy();h=np.tile(initial,(n,1));fixed=initial/initial.sum()
        for month in range(max_months):
          h[:,:-1]*=(1+paths[:,month,:][:,col])
          total=h.sum(axis=1);q=np.tile(fixed[:-1],(n,1))
          for _ in range(3):
            factor=np.maximum(0,1-np.minimum(c['minimum_cash_reserve_cad']/np.maximum(total,1e-12),1))
            maxsum=np.minimum(q.sum(axis=1),factor)
            q*=np.divide(maxsum,q.sum(axis=1),out=np.zeros(n),where=q.sum(axis=1)>0)[:,None]
          costs=np.zeros(n)
          for _ in range(25):
            new=fee*np.abs(q*(total-costs)[:,None]-h[:,:-1]).sum(axis=1)
            if np.max(np.abs(new-costs))<1e-6:costs=new;break
            costs=new
          # Preserve reserve after fees by shrinking risky weights if needed.
          for _ in range(3):
            nav=total-costs;allowed=np.maximum(0,1-c['minimum_cash_reserve_cad']/np.maximum(nav,1e-12))
            scale=np.minimum(1,np.divide(allowed,q.sum(axis=1),out=np.ones(n),where=q.sum(axis=1)>0))
            q*=scale[:,None]
            for _ in range(15):costs=fee*np.abs(q*(total-costs)[:,None]-h[:,:-1]).sum(axis=1)
          nav=total-costs;h[:,:-1]=q*nav[:,None];h[:,-1]=(1-q.sum(axis=1))*nav
          year=(month+1)/12
          if year in c['horizon_sensitivity_years']:
            end=h.sum(axis=1)
            summaries.append({'universe':universe,'strategy':strategy,'horizon_years':int(year),'simulation_paths':n,
              'method':'historical_joint_block_bootstrap_fixed_latest_policy',
              'p05_terminal_assets_cad':float(np.quantile(end,.05)),'median_terminal_assets_cad':float(np.median(end)),
              'p95_terminal_assets_cad':float(np.quantile(end,.95)),
              'probability_below_initial_financial_assets':float(np.mean(end<c['financial_assets_cad'])),
              'initial_policy_weights_change_with_horizon':False})
    pd.DataFrame(summaries).to_csv(out/'horizon_projection_illustrative.csv',index=False)



def evaluate_forecasts(engine,out):
    rows=[]
    for i,day in enumerate(engine.monthly.index[:-1]):
        try:forecasts,audit=engine.forecast(day)
        except ValueError:continue
        target_day=engine.monthly.index[i+1]
        for asset in ASSETS:
            rows.append({'decision_date':str(day.date()),'target_month_end':str(target_day.date()),
                'asset':asset,'actual_next_month_return':float(engine.monthly.loc[target_day,asset]),
                'AI_Ridge':forecasts[asset]['AI_Ridge'],'historical_mean':forecasts[asset]['Markowitz']})
    f=pd.DataFrame(rows);f.to_csv(out/'forecast_history.csv',index=False)
    summary=[]
    for asset,g in f.groupby('asset'):
        for method in ['AI_Ridge','historical_mean']:
            error=g[method]-g.actual_next_month_return
            summary.append({'asset':asset,'forecast_method':method,'months':len(g),
                'RMSE':float(np.sqrt(np.mean(error**2))),'MAE':float(np.mean(np.abs(error)))})
    pd.DataFrame(summary).to_csv(out/'forecast_accuracy.csv',index=False)


def make_charts(base,history,out):
    colors=['#325D88','#3F91B5','#82B6C6','#AFB9C6','#CCA854','#E5E7EB']
    pivot=base.pivot(index=['universe','strategy'],columns='asset',values='weight').fillna(0).reindex(columns=ALL_ASSETS)
    ax=pivot.plot.bar(stacked=True,color=colors,figsize=(9,4.7),width=.65)
    ax.set_ylabel('Weight (including emergency cash)');ax.set_xlabel('Universe / strategy');ax.set_ylim(0,1)
    ax.set_title('Historical snapshot: allocation as of '+base.asof_date.iloc[0]);ax.legend(ncol=6,loc='upper center',bbox_to_anchor=(.5,-.27))
    ax.set_xticklabels([f'{u} / {s}' for u,s in pivot.index],rotation=0,fontsize=9)
    plt.tight_layout();plt.savefig(out/'baseline_weights.png',dpi=180,bbox_inches='tight');plt.close()
    if history is not None:
        fig,ax=plt.subplots(figsize=(9,4.7))
        for (u,s),g in history.groupby(['universe','strategy']):
            growth=(1+g.daily_net_return).cumprod()
            ax.plot(pd.to_datetime(g.date),growth,label=f'{u} / {s}',linewidth=1.5)
        ax.set_ylabel('Growth of CAD 1, net of modeled trading costs');ax.set_title('Historical out-of-sample portfolio comparison')
        ax.legend(fontsize=9);fig.autofmt_xdate();plt.tight_layout();plt.savefig(out/'backtest_growth.png',dpi=180);plt.close()


def write_notes(cfg,daily,monthly,out):
    c=cfg['client'];a=cfg['implementation_assumptions']
    notes=f'''# 第 3 部分模型说明与运行方法

## 已确认客户参数（来自修改后的画像）
金融资产 CAD {c['financial_assets_cad']:,.0f}，包含现金；学生贷款 CAD {c['student_loan_balance_cad']:,.0f}；初始净财富 CAD {c['financial_assets_cad']-c['student_loan_balance_cad']:,.0f}。
现金目标 CAD {c['minimum_cash_reserve_cad']:,.0f}；每月必要支出 CAD {c['essential_monthly_expenses_cad']:,.0f}，已含最低还贷。
基准净投入/提款为 0；效用 U=E[R]-A/2 Var(R)，A={c['risk_aversion_coefficient']}，使用月度简单收益及月度方差。
贷款用于说明初始净财富，未虚构贷款利率或未来贷款余额；普通还款在基准中由组合外收入承担。

## 输入数据
日收益 {len(daily)} 条（{daily.index[0].date()} 至 {daily.index[-1].date()}），完整月收益 {len(monthly)} 条。
U1：XIC、XSP、XFH、XBB、CASH；U2 增加 CGL。全部使用资料中现成 CAD 收益，现金收益假设为零。
相关系数和风险估计从历史切片重算，不使用全样本摘要做历史决策。ETF 费用已反映于数据，不重复扣管理费。

## AI 与基准
AI 每只 ETF 使用 1、3、12 月历史收益与 12 月波动率四个特征，StandardScaler + Ridge(alpha={a['ridge_alpha']})。
至少 {a['minimum_training_months']} 个已实现训练标签，最多最近 {a['maximum_training_months']} 个；不使用测试期调参。标准化仅拟合训练集。
Markowitz 用最近 {a['historical_mean_months']} 个月样本均值。两者共用 Ledoit-Wolf 风险估计、效用、资产、现金和交易规则。
风险估计用截至信号日最近 {a['covariance_daily_observations']} 个日收益，乘 {a['trading_days_per_month']} 近似月协方差。
alpha、特征和窗口是固定研究设定，可做敏感性分析；模型有预测不确定性，未预设 AI 一定胜出。

## 明确标注的程序假设（可编辑 JSON）
每只 ETF 的权重上限 {a['maximum_single_etf_weight']:.0%}（以包含现金的总金融资产为分母），禁止做空与杠杆。
交易费为每笔 ETF 买卖金额的 {a['transaction_cost_bps_per_etf_dollar_traded']} bps，非实测点差。现金侧不重复收费。
成本在自融资约束内计算；优化器最大化扣当次交易费后的下一月均值方差效用。
每月末发信号，下一交易日收盘执行；该日市场收益先归原持仓，防止用月末信息反赚同一收盘前的收益。
21 日组合年化波动超过 {a['risk_trigger_annual_volatility']:.0%}，或回撤超过 {a['risk_trigger_drawdown']:.0%}，触发下一日收盘再平衡；冷却期 {a['risk_trigger_cooldown_trading_days']} 个交易日。
风险触发使用最近完整月份的收益预测，并以信号日已有日收益更新风险估计；所有策略规则一致。

## 现金与财富冲击
现金目标为固定 CAD 金额，每次按当前金融资产重算现金比例，不永久锁定初始 49.75%。
紧急支出先用现金，再仅卖出补足费用所需的 ETF，计卖出费；不足则记录未获资助支出。
紧急动用储备后，允许现金低于原目标，记录 reserve gap；不强制立刻卖光 ETF 补回储备。后续新增盈余先补现金。
场景中的市场跌幅、预期变化、波动倍数和相关性变化是显式假设，Ridge 并不自动理解新闻。
市场损失先作用于原有持仓，再处理现金流和重新配置；不会在冲击前提前卖出。
2020 年疫情窗口由真实历史回测截取；其余场景为静态压力测试，不能声称已模拟长期衰退的完整动态路径。

## 期限（3/5/10 年）
当前效用是一期间收益的均值方差目标。在 A、现金目标和机会集固定时，期限本身不会自动改变初始权重。
期限对未来财富分布的影响用联合 3 个月区块 bootstrap 显示，采用固定的最近目标权重、月度再平衡和现金下限。
这是示意投影，不是完整未来动态 AI 策略、不是真实预测，也不是 10 年独立样本外回测；同一批路径用于所有比较。
若组内要求期限必须改变初始权重，需要另加明确的终端用款/风险约束，不能无依据修改 A。

## 运行
把程序和原始 Excel 放在同一目录：
python portfolio_model.py --stage baseline
python portfolio_model.py --stage all
可选：--data "文件路径"；--config portfolio_config.json；--scenarios scenario_assumptions.json；--outdir 自选目录。
不要覆盖原始 Excel。默认运行 baseline，结果写入独立的 portfolio_results 文件夹。

## 给 4、5 号的结果
baseline_allocations：最近历史快照配置；forecast_audit_latest：预测及训练标签日期。
allocation_targets/trades/holdings/portfolio_history：信号、执行、持仓、现金、成本与组合价值。
backtest_metrics：主要绩效，用零现金收益作 Sharpe 的比较基准，不冒称观测无风险利率。
scenario_summary/scenario_weights：冲击损失、资金流、前后权重、储备缺口；场景参数可替换。
sensitivity_allocations：风险厌恶、金融资产和现金覆盖期的单因素敏感性。
horizon_projection_illustrative：3/5/10 年固定政策投影。
forecast_history/forecast_accuracy：逐月样本外收益预测及 RMSE、MAE；没有用此评估结果倒推选择模型参数。
收益预测准确性和投资效用是不同指标；AI 不一定胜出。零 ETF 权重是当前约束下的优化结果，并非数据遗漏。

## 官方实现参考
https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html
https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html
'''
    (out/'README_Model_Methodology.md').write_text(notes,encoding='utf-8')
    save_json(out/'portfolio_config_used.json',cfg)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--scenarios',type=Path)
    parser.add_argument('--stage',choices=['baseline','backtest','scenarios','all'],default='baseline')
    parser.add_argument('--outdir',type=Path,default=Path('portfolio_results'))
    args=parser.parse_args();cfg=load_config(args.config)
    candidates=[Path('ETF_Data_CAD_Hedged(1).xlsx'),Path('ETF_Data_CAD_Hedged.xlsx'),
                Path(__file__).resolve().parent/'ETF_Data_CAD_Hedged(1).xlsx']
    data=args.data or next((p for p in candidates if p.exists()),None)
    if data is None:raise FileNotFoundError('Put the supplied ETF workbook beside this program or specify --data PATH.')
    args.outdir.mkdir(parents=True,exist_ok=True)
    daily,monthly=load_data(data);engine=ForecastEngine(daily,monthly,cfg)
    base=baseline(engine,cfg,args.outdir);history=None
    print('\nBASELINE SNAPSHOT (historical data as of '+str(monthly.index[-1].date())+')')
    print((base.pivot(index=['universe','strategy'],columns='asset',values='weight').fillna(0)*100).round(2).to_string())
    if args.stage in ['backtest','all']:
        history,metrics=backtest(engine,cfg,args.outdir)
        evaluate_forecasts(engine,args.outdir)
        print('\nHISTORICAL OUT-OF-SAMPLE COMPARISON')
        print(metrics.to_string(index=False))
    if args.stage in ['scenarios','all']:
        run_scenarios(engine,cfg,base,args.outdir,args.scenarios)
        sensitivity(engine,cfg,args.outdir)
        project_horizons(engine,cfg,base,args.outdir)
    make_charts(base,history,args.outdir);write_notes(cfg,daily,monthly,args.outdir)
    print('\nResults:',args.outdir.resolve())
    print('Client inputs are confirmed in the revised portrait. Model settings/costs/caps and synthetic shocks are research assumptions; see README.')


if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,ImportError) as error:raise SystemExit('MODEL INPUT ERROR: '+str(error))
