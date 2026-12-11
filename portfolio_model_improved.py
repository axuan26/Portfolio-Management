#!/usr/bin/env python3
"""Diversified anchor + limited AI overlay, with a no-trade band.
Academic development comparison using supplied historical CAD ETF returns.
Run: python portfolio_model_improved.py --stage all
The original model is preserved unchanged in portfolio_model_original.py.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import portfolio_model_original as core
from portfolio_data import ASSETS, ALL_ASSETS, UNIVERSES, BASE_WEIGHTS, DEFAULT_DATA, configure_legacy_engine
from portfolio_optimizer import optimize_weights

configure_legacy_engine(core)
STRATEGIES=['AI_Ridge','Markowitz','Diversified_Base','Anchored_Historical','AI_Overlay']
NEW_STRATEGIES=STRATEGIES[2:]
DEFAULT_CONFIG=copy.deepcopy(core.DEFAULT_CONFIG)
DEFAULT_CONFIG['client'].update({
    'gross_annual_income_cad':70000.0, 'cashflow_mode':'manual',
    'monthly_take_home_income_cad':None, 'other_monthly_expenses_cad':None,
    'budget_contribution_policy':'all_surplus', 'confirmed_monthly_contribution_cad':None,
    'reserve_from_expenses':True, 'freeze_etf_buys_when_reserve_depleted':True})
DEFAULT_CONFIG['overlay_assumptions']={
    'base_sleeve_weights':copy.deepcopy(BASE_WEIGHTS),
    'ai_forecast_weight':.25,
    'maximum_sleeve_tilt':.05,
    'tracking_penalty_monthly':.10,
    'cost_multiplier_in_objective':2.0,
    'no_trade_band_total_weight':.02,
    'interpretation':'Fixed research choices, selected before this comparison run; no parameter search.',
    'evaluation_status':'2019-2025 already inspected; this revision is a development comparison, NOT a fresh independent test.'}
DEFAULT_CONFIG['provenance'].update({
 'client_extension':'Proposed member-1 supplement; unchanged baseline, optional budget inputs. No inferred Canadian tax rate.',
 'new_model':'One fixed diversified-anchor variant plus a no-AI matched control and a fixed-base reference.',
 'cost':'Actual charged fee remains 10 bps; objective multiplier 2 is a turnover deterrent, not an extra charged fee.',
 'horizon':'Horizon changes bootstrap length, not A or allocation. No future Ridge refits in illustrations.',
 'market_data':'data/model_source.xlsx; all eight daily CAD returns derived from adjusted_close_cad; monthly returns derived consistently.',
 'base_weights':'Transparent policy: 50% equity/sector ETFs, 35% bonds, 15% gold within ETF sleeve; final U2 splits old XFH10% into XFH5% and XEC5%. Not fitted.',
 'cashflow_timing':'Scheduled net contributions/withdrawals at month-end after market return; dated client changes and one-off emergencies at first trading day.'})


def save(path,obj):core.save_json(path,obj)


def load_config(path=None):
    cfg=copy.deepcopy(DEFAULT_CONFIG)
    if path:
        override=json.loads(Path(path).read_text(encoding='utf-8-sig'))
        for section,values in override.items():
            if section not in cfg:raise ValueError(f'Unknown section {section}')
            cfg[section].update(values)
    c=cfg['client'];a=cfg['implementation_assumptions'];o=cfg['overlay_assumptions']
    for k in ['financial_assets_cad','student_loan_balance_cad','essential_monthly_expenses_cad',
              'cash_coverage_months','monthly_contribution_cad','monthly_withdrawal_cad']:
        if not np.isfinite(c[k]) or c[k]<0:raise ValueError(f'Invalid {k}')
    if c['financial_assets_cad']<=0 or c['risk_aversion_coefficient']<=0:raise ValueError('Positive assets and A required.')
    if c['utility_function']!='mean_variance_of_portfolio_simple_return':raise ValueError('Unsupported utility.')
    if a['allow_short_selling'] or a['allow_leverage'] or a['cash_nominal_return']!=0:raise ValueError('Long-only, no leverage, zero cash return required.')
    if not 0<a['maximum_single_etf_weight']<=1:raise ValueError('Invalid ETF cap.')
    if not 0<=a['transaction_cost_bps_per_etf_dollar_traded']<1000:raise ValueError('Invalid trading cost.')
    if not 0<=o['ai_forecast_weight']<=1 or not 0<=o['maximum_sleeve_tilt']<1:raise ValueError('Invalid overlay setting.')
    if o['tracking_penalty_monthly']<=0 or o['cost_multiplier_in_objective']<1:raise ValueError('Invalid penalty.')
    if not 0<=o['no_trade_band_total_weight']<1:raise ValueError('Invalid trade band.')
    for u,assets in UNIVERSES.items():
        b=o['base_sleeve_weights'][u]
        if set(b)!=set(assets) or min(b.values())<0 or not np.isclose(sum(b.values()),1):raise ValueError(f'Invalid base for {u}')
    validate_client(c)
    c['minimum_cash_reserve_cad']=reserve_target(c)
    return cfg


def validate_client(c):
    if c['cashflow_mode'] not in ['manual','budget']:raise ValueError('cashflow_mode must be manual or budget.')
    if c['cashflow_mode']=='budget':
        for k in ['monthly_take_home_income_cad','other_monthly_expenses_cad']:
            if c.get(k) is None or not np.isfinite(c[k]) or c[k]<0:raise ValueError(f'Budget mode needs explicit nonnegative {k}.')
        if c['monthly_contribution_cad'] or c['monthly_withdrawal_cad']:
            raise ValueError('Budget mode cannot also use scheduled manual contributions/withdrawals.')
    policy=c.get('budget_contribution_policy','all_surplus')
    if policy not in ['all_surplus','confirmed_amount']:
        raise ValueError('budget_contribution_policy must be all_surplus or confirmed_amount.')
    amount=c.get('confirmed_monthly_contribution_cad')
    if amount is not None and (isinstance(amount,bool) or not np.isfinite(amount) or amount<0):
        raise ValueError('Confirmed monthly contribution must be a nonnegative amount.')
    if c['cashflow_mode']=='budget' and policy=='confirmed_amount' and amount is None:
        raise ValueError('Confirm an explicit monthly contribution amount, including zero.')
    for k in ['essential_monthly_expenses_cad','cash_coverage_months','minimum_cash_reserve_cad','risk_aversion_coefficient']:
        if not np.isfinite(c[k]) or c[k]<0 or (k=='risk_aversion_coefficient' and c[k]<=0):raise ValueError(f'Invalid client input {k}')


def reserve_target(c):
    if c['reserve_from_expenses']:return float(c['essential_monthly_expenses_cad']*c['cash_coverage_months'])
    return float(c['minimum_cash_reserve_cad'])


def cashflow_budget(c):
    validate_client(c)
    if c['cashflow_mode']=='manual':
        return float(c['monthly_contribution_cad']),float(c['monthly_withdrawal_cad'])
    net=float(c['monthly_take_home_income_cad']-c['essential_monthly_expenses_cad']-c['other_monthly_expenses_cad'])
    contribution=max(0.,net)
    if c.get('budget_contribution_policy','all_surplus')=='confirmed_amount':
        # A standing instruction cannot invest money the current budget lacks.
        # Income losses reduce/pause transfers without changing risk preference.
        contribution=min(contribution,float(c['confirmed_monthly_contribution_cad']))
    return contribution,max(0.,-net)


def budget_summary(c):
    contribution,withdrawal=cashflow_budget(c)
    budget=c['cashflow_mode']=='budget'
    surplus=float(c['monthly_take_home_income_cad']-c['essential_monthly_expenses_cad']-c['other_monthly_expenses_cad']) if budget else None
    requested=c.get('confirmed_monthly_contribution_cad') if budget and c.get('budget_contribution_policy')=='confirmed_amount' else None
    return {'mode':c['cashflow_mode'], 'budget_surplus_cad':surplus,
      'contribution_policy':c.get('budget_contribution_policy','all_surplus'),
      'confirmed_instruction_cad':requested, 'actual_monthly_contribution_cad':contribution,
      'monthly_withdrawal_cad':withdrawal,
      'monthly_savings_outside_managed_account_cad':max(0.,surplus-contribution) if budget else None,
      'instruction_reduced_to_available_surplus':requested is not None and contribution<requested,
      'scope':'managed_account_only; outside savings are not available for simulated withdrawals'}


def load_events(path=None):
    events=json.loads(Path(path).read_text(encoding='utf-8-sig')) if path else []
    allowed={'date','client_updates','one_off_inflow_cad','one_off_expense_cad','label'}
    updates_allowed={'gross_annual_income_cad','cashflow_mode','monthly_take_home_income_cad',
      'essential_monthly_expenses_cad','other_monthly_expenses_cad','cash_coverage_months',
      'minimum_cash_reserve_cad','reserve_from_expenses','monthly_contribution_cad',
      'monthly_withdrawal_cad','risk_aversion_coefficient','budget_contribution_policy',
      'confirmed_monthly_contribution_cad'}
    seen=[]
    for event in events:
        if set(event)-allowed:raise ValueError('Unknown event field.')
        day=pd.Timestamp(event['date']);seen.append(day)
        if day.day!=1:raise ValueError('Events must be dated calendar month starts; applied on first trading day.')
        if set(event.get('client_updates',{}))-updates_allowed:raise ValueError('Unknown client update.')
        for key in ['one_off_inflow_cad','one_off_expense_cad']:
            value=event.get(key,0)
            if not np.isfinite(value) or value<0:raise ValueError('Invalid one-off event amount.')
    if seen!=sorted(seen) or len(set(seen))!=len(seen):raise ValueError('Events must have sorted, unique dates.')
    return {d.to_period('M'):event for d,event in zip(seen,events)}


class ForecastEngine(core.ForecastEngine):
    def estimate(self,asof,assets,strategy):
        if strategy in ['AI_Ridge','Markowitz']:return super().estimate(asof,assets,strategy)
        hist,cov,audit=super().estimate(asof,assets,'Markowitz')
        if strategy=='AI_Overlay':
            ai,_,_=super().estimate(asof,assets,'AI_Ridge')
            alpha=self.cfg['overlay_assumptions']['ai_forecast_weight']
            return (1-alpha)*hist+alpha*ai,cov,audit
        if strategy in ['Diversified_Base','Anchored_Historical']:return hist,cov,audit
        raise ValueError('Unknown strategy '+strategy)


def anchor_optimize(mu,cov,h,A,floor,cap,fee,base,o,fixed_base=False):
    """Convex QP in pre-trade NAV units with actual self-financing trading costs.
    Mix bounds are +/-5 percentage points OF THE ETF SLEEVE (not total NAV).
    The tracking anchor is diversified available capital, not hindsight weights.
    Extra cash is allowed where risk/caps/costs favor it.
    """
    h=np.asarray(h,dtype=float);total=float(h.sum());n=len(mu)
    if total<=1e-8:return h.copy(),0.,{'solver':'empty_account'}
    old=h[:-1]/total;floor=min(float(floor),total-fee*float(h[:-1].sum()))
    if fixed_base:
        # Along the fixed diversified ray, both cash and post-fee caps are
        # monotone here. Bisection avoids degeneracy of a linear SLSQP objective.
        base=np.asarray(base,float);lo=0.;hi=total
        for _ in range(80):
            sleeve=(lo+hi)/2;risky=sleeve*base
            cost=fee*float(np.abs(risky-h[:-1]).sum());nav=total-cost
            feasible=(nav-sleeve>=max(0.,floor)-1e-10 and (risky<=cap*nav+1e-10).all())
            if feasible:lo=sleeve
            else:hi=sleeve
        risky=lo*base;cost=fee*float(np.abs(risky-h[:-1]).sum())
        values=np.r_[risky,total-risky.sum()-cost]
        return values,cost,{'solver':'fixed_base_monotone_bisection','feasible_floor':floor,'requested_floor':float(floor)}
    floor=max(0.,floor);budget=max(0.,1-floor/total)
    base=np.asarray(base,float);anchor=base*budget
    cov=(cov+cov.T)/2
    if np.linalg.eigvalsh(cov).min() < -1e-10:raise ValueError('Covariance not PSD.')
    lam=float(o['tracking_penalty_monthly']);cm=float(o['cost_multiplier_in_objective'])
    tilt=0. if fixed_base else float(o['maximum_sleeve_tilt'])
    lower_mix=np.maximum(0,base-tilt);upper_mix=np.minimum(1,base+tilt)
    def objective(z):
        y=z[:n];u=z[n:]
        if fixed_base:return 100*(-float(y.sum())+fee*float(u.sum()))
        return 100*(.5*A*float(y@cov@y)-float(mu@y)+.5*lam*float((y-anchor)@(y-anchor))+cm*fee*float(u.sum()))
    def gradient(z):
        if fixed_base:return 100*np.r_[-np.ones(n),np.full(n,fee)]
        return 100*np.r_[A*cov@z[:n]-mu+lam*(z[:n]-anchor),np.full(n,cm*fee)]
    matrix=[];rhs=[]
    matrix.append(np.r_[-np.ones(n),-np.full(n,fee)]);rhs.append(-(1-floor/total))
    for i in range(n):
        r=np.zeros(2*n);r[i]=-1;r[n+i]=1;matrix.append(r);rhs.append(-old[i])
        r=np.zeros(2*n);r[i]=1;r[n+i]=1;matrix.append(r);rhs.append(old[i])
        r=np.r_[np.zeros(n),-np.full(n,cap*fee)];r[i]=-1;matrix.append(r);rhs.append(-cap)
        # yi >= lower_mix[i] * sum(y). Fixed-base equalities handled below.
        if not fixed_base:
            r=np.r_[-np.full(n,lower_mix[i]),np.zeros(n)];r[i]+=1;matrix.append(r);rhs.append(0.)
            r=np.r_[np.full(n,upper_mix[i]),np.zeros(n)];r[i]-=1;matrix.append(r);rhs.append(0.)
    matrix=np.array(matrix);rhs=np.array(rhs)
    constraints=[{'type':'ineq','fun':lambda z:matrix@z-rhs,'jac':lambda z:matrix}]
    if fixed_base:
        eq=np.zeros((n-1,2*n))
        for i in range(n-1):eq[i,:n]=-base[i];eq[i,i]+=1
        constraints.append({'type':'eq','fun':lambda z:eq@z,'jac':lambda z:eq})
    initial=np.r_[np.zeros(n),old]
    result=None
    for tol in [1e-12,1e-10]:
        opt=minimize(objective,initial,jac=gradient,method='SLSQP',bounds=[(0,1)]*n+[(0,2)]*n,
                     constraints=constraints,options={'ftol':tol,'maxiter':600})
        if opt.success and (matrix@opt.x-rhs).min()>=-1e-7:
            if fixed_base and abs(eq@opt.x).max()>1e-7:continue
            result=opt;break
    if result is None:raise RuntimeError('Anchor optimization failed: '+str(opt.message))
    risky=result.x[:n]*total
    cost=fee*float(np.abs(risky-h[:-1]).sum());values=np.r_[risky,total-risky.sum()-cost]
    if values.min() < -.005 or values[-1]<floor-.005:raise AssertionError('Cash accounting failed.')
    if max(risky/max(values.sum(),1e-12))>cap+1e-7:raise AssertionError('ETF cap violated.')
    if risky.sum()>1e-6:
        mix=risky/risky.sum()
        if (mix<lower_mix-1e-6).any() or (mix>upper_mix+1e-6).any():raise AssertionError('Sleeve tilt bound violated.')
    if abs(values.sum()+cost-total)>1e-5:raise AssertionError('Self financing failed.')
    return values,cost,{'solver':'anchor_SLSQP_success','feasible_floor':floor,'requested_floor':float(floor)}


def allocate(engine,cfg,signal,universe,strategy,h,c,floor,apply_band=True,recovery=False,mu_override=None,cov_override=None):
    assets=UNIVERSES[universe];a=cfg['implementation_assumptions'];o=cfg['overlay_assumptions']
    fee=a['transaction_cost_bps_per_etf_dollar_traded']/10000;cap=a['maximum_single_etf_weight']
    mu,cov,_=engine.estimate(signal,assets,strategy)
    if mu_override is not None:mu=mu_override
    if cov_override is not None:cov=cov_override
    if recovery and c['freeze_etf_buys_when_reserve_depleted']:
        # Freeze purchases. Sell only if necessary to enforce the hard ETF cap;
        # do not liquidate the remaining portfolio merely to refill the reserve.
        total=float(h.sum());cost=0.;old_risky=h[:-1].copy()
        for _ in range(100):
            risky=np.minimum(old_risky,cap*max(0.,total-cost))
            new_cost=fee*float((old_risky-risky).sum())
            if abs(new_cost-cost)<1e-10:cost=new_cost;break
            cost=new_cost
        risky=np.minimum(old_risky,cap*max(0.,total-cost))
        cost=fee*float((old_risky-risky).sum())
        values=np.r_[risky,total-risky.sum()-cost]
        sold=float((old_risky-risky).sum())
        action='reserve_recovery_cap_sale' if sold>1e-5 else 'reserve_recovery_hold'
        return values,cost,{'action':action,'max_target_change':0.,'solver':'sell_only_cap_repair'}
    if strategy in ['AI_Ridge','Markowitz']:
        values,cost,info=optimize_weights(mu,cov,h,c['risk_aversion_coefficient'],floor,cap,fee)
    else:
        b=np.array([o['base_sleeve_weights'][universe][x] for x in assets])
        values,cost,info=anchor_optimize(mu,cov,h,c['risk_aversion_coefficient'],floor,cap,fee,b,o,strategy=='Diversified_Base')
    total=float(h.sum());nav=float(values.sum())
    change=float(np.max(np.abs(values/max(nav,1e-12)-h/max(total,1e-12))))
    constraint_breach=(h[-1]<floor-.005 or (total>0 and np.max(h[:-1]/total)>cap+1e-7))
    initial_cash_only=float(h[:-1].sum())<1e-8 and total>floor+.005
    if strategy in NEW_STRATEGIES and apply_band and not constraint_breach and not initial_cash_only and change<o['no_trade_band_total_weight']:
        return h.copy(),0.,{**info,'action':'skipped_no_trade_band','max_target_change':change}
    action='executed' if cost>1e-7 or np.max(np.abs(values-h))>1e-5 else 'no_trade_optimal'
    return values,cost,{**info,'action':action,'max_target_change':change}


def first_signal(engine,cfg):
    requested=pd.Timestamp(cfg['implementation_assumptions']['backtest_requested_start'])-pd.offsets.MonthEnd(1)
    for day in engine.monthly.index[:-1]:
        if day<requested:continue
        try:engine.forecast(day);return day
        except ValueError:continue
    raise ValueError('No eligible start.')


def baseline(engine,cfg,out):
    c=copy.deepcopy(cfg['client']);signal=engine.monthly.index[-1];rows=[]
    for u,assets in UNIVERSES.items():
        for s in STRATEGIES:
            h=np.r_[np.zeros(len(assets)),c['financial_assets_cad']]
            v,cost,info=allocate(engine,cfg,signal,u,s,h,c,reserve_target(c),apply_band=False)
            for asset,value in zip(assets+['CASH'],v):
                rows.append({'asof_date':str(signal.date()),'universe':u,'strategy':s,'asset':asset,
                 'weight':value/v.sum(),'amount_cad':value,'initial_trading_cost_cad':cost,
                 'cash_reserve_target_cad':reserve_target(c),'portfolio_value_after_cost_cad':float(v.sum())})
    frame=pd.DataFrame(rows);frame.to_csv(out/'baseline_allocations.csv',index=False);return frame


def backtest(engine,cfg,out,events=None):
    events=events or {};signal0=first_signal(engine,cfg)
    eligible=engine.daily.index[engine.daily.index>signal0]
    months=engine.daily.groupby(engine.daily.index.to_period('M')).apply(lambda g:g.index[0])
    month_starts={pd.Timestamp(x) for x in months.values}
    # An as-of historical request can end mid-month: do not credit an unearned
    # month-end salary transfer merely because the daily slice ends there.
    month_ends=set(engine.monthly.index)
    if events:
        eval_months=set(eligible.to_period('M'))
        if set(events)-eval_months:raise ValueError('Events must lie within evaluation months.')
    rows=[];trades=[];allocs=[];attempts=[];holdings=[]
    a=cfg['implementation_assumptions'];fee=a['transaction_cost_bps_per_etf_dollar_traded']/10000
    for u,assets in UNIVERSES.items():
      for s in STRATEGIES:
        c=copy.deepcopy(cfg['client']);h=np.r_[np.zeros(len(assets)),c['financial_assets_cad']]
        returns=[];unit_value=1.;peak=1.;pending=None;last_attempt=-10000;depleted=False
        for counter,day in enumerate(eligible):
            if counter==0 or day.month!=eligible[counter-1].month:
                signal=engine.daily.index[engine.daily.index<day][-1];pending={'signal':signal,'reason':'monthly'}
            before=float(h.sum());h*=1+engine.daily.loc[day,assets+['CASH']].to_numpy()
            flow=0.;cost=0.;unfunded=0.;event_label=''
            income=0.;expense=0.
            if day in month_starts:
                event=events.get(day.to_period('M'),{})
                c.update(event.get('client_updates',{}));validate_client(c)
                target=reserve_target(c);c['minimum_cash_reserve_cad']=target
                income=event.get('one_off_inflow_cad',0.);expense=event.get('one_off_expense_cad',0.)
                event_label=event.get('label','')
            if day in month_ends:
                regular_income,regular_expense=cashflow_budget(c)
                income+=regular_income;expense+=regular_expense
            if income>0 or expense>0:
                target=reserve_target(c)
                h[-1]+=income;flow+=income
                if h[-1]>=target-.005:depleted=False
                if expense>0:
                    old=h.copy();h,actual,unfunded,sale_cost=core.withdraw_funds(h,expense,fee)
                    flow-=actual;cost+=sale_cost;depleted=True
                    for j,asset in enumerate(assets):
                        delta=h[j]-old[j]
                        if abs(delta)>1e-6:trades.append({'universe':u,'strategy':s,'signal_date':'',
                         'execution_date':str(day.date()),'reason':'cashflow_sale','asset':asset,
                         'trade_amount_cad':delta,'cost_cad':fee*abs(delta)})
            target=reserve_target(c)
            if h[-1]>=target-.005:depleted=False
            reb_reason='';signal_str='';action='';attempt_reason=''
            if pending is not None:
                signal=pending['signal'];attempt_reason=pending['reason'];assert signal<day
                signal_str=str(signal.date());floor=min(target,h[-1]) if depleted else target;old=h.copy()
                h,reb_cost,info=allocate(engine,cfg,signal,u,s,h,c,floor,recovery=depleted)
                cost+=reb_cost;action=info['action'];last_attempt=counter;pending=None
                attempts.append({'universe':u,'strategy':s,'signal_date':signal_str,'execution_date':str(day.date()),
                   'reason':attempt_reason,'action':action,'max_target_weight_change':info['max_target_change'],
                   'trading_cost_cad':reb_cost,'cash_target_cad':target})
                # Preserve legacy rebalance counts for originals; new counts report actual trades.
                if s in ['AI_Ridge','Markowitz'] or action in ['executed','reserve_recovery_cap_sale']:reb_reason=attempt_reason
                for j,asset in enumerate(assets):
                    delta=h[j]-old[j]
                    if abs(delta)>1e-6:trades.append({'universe':u,'strategy':s,'signal_date':signal_str,
                     'execution_date':str(day.date()),'reason':attempt_reason,'asset':asset,
                     'trade_amount_cad':delta,'cost_cad':fee*abs(delta)})
                for asset,value in zip(assets+['CASH'],h):
                    allocs.append({'universe':u,'strategy':s,'decision_date':signal_str,'execution_date':str(day.date()),
                        'asset':asset,'action':action,'target_weight':value/h.sum() if h.sum()>0 else 0.,
                        'target_amount_cad':value,'trading_cost_cad':reb_cost,'cash_floor_cad':floor})
            value=float(h.sum());ret=(value-flow)/before-1 if before>1e-8 else 0.
            returns.append(ret);unit_value*=1+ret;peak=max(peak,unit_value);dd=unit_value/peak-1
            vol=float(np.std(returns[-21:],ddof=1)*np.sqrt(252)) if len(returns)>=21 else 0.
            if (vol>a['risk_trigger_annual_volatility'] or dd<-a['risk_trigger_drawdown']) and counter-last_attempt>=a['risk_trigger_cooldown_trading_days']:
                pending={'signal':day,'reason':'risk_trigger'}
            rows.append({'universe':u,'strategy':s,'date':str(day.date()),'portfolio_value_cad':value,
             'daily_net_return':ret,'external_cashflow_cad':flow,'transaction_cost_cad':cost,
             'cash_balance_cad':h[-1],'reserve_target_cad':target,'reserve_gap_cad':max(0,target-h[-1]),
             'unfunded_withdrawal_cad':unfunded,'drawdown':dd,'trailing_annual_volatility':vol,
             'rebalance_reason':reb_reason,'attempt_reason':attempt_reason,'action':action,
             'signal_date':signal_str,'client_event':event_label,'gross_annual_income_cad':c['gross_annual_income_cad']})
            if reb_reason or day in engine.monthly.index:
                for asset,v in zip(assets+['CASH'],h):
                    holdings.append({'universe':u,'strategy':s,'date':str(day.date()),'asset':asset,
                     'value_cad':v,'weight':v/value if value>0 else 0.})
            if h.min()<-.005:raise AssertionError('Negative holdings.')
    history=pd.DataFrame(rows);history.to_csv(out/'portfolio_history.csv',index=False)
    pd.DataFrame(trades).to_csv(out/'trades.csv',index=False)
    pd.DataFrame(allocs).to_csv(out/'allocation_targets.csv',index=False)
    attempts=pd.DataFrame(attempts);attempts.to_csv(out/'rebalance_attempts.csv',index=False)
    pd.DataFrame(holdings).to_csv(out/'holdings.csv',index=False)
    history.loc[history.date.between('2020-02-01','2020-06-30')].to_csv(out/'covid_2020_historical_window.csv',index=False)
    metrics=[]
    for (u,s),g in history.groupby(['universe','strategy']):
        r=g.daily_net_return.to_numpy();growth=float(np.prod(1+r));vol=float(np.std(r,ddof=1)*np.sqrt(252))
        curve=np.r_[1,np.cumprod(1+r)];maxdd=float((curve/np.maximum.accumulate(curve)-1).min())
        att=attempts[(attempts.universe==u)&(attempts.strategy==s)]
        trades_group=pd.DataFrame(trades)
        trades_group=trades_group[(trades_group.universe==u)&(trades_group.strategy==s)]
        metrics.append({'universe':u,'strategy':s,'first_trade_date':g.date.iloc[0],'last_date':g.date.iloc[-1],
         'trading_days':len(g),'net_total_return':growth-1,'annualized_return':growth**(252/len(g))-1,
         'annualized_volatility':vol,'sharpe_using_zero_cash_return':float(r.mean()*252/vol) if vol>1e-12 else None,
         'maximum_drawdown':maxdd,'ending_portfolio_value_cad':float(g.portfolio_value_cad.iloc[-1]),
         'total_trading_cost_cad':float(g.transaction_cost_cad.sum()),
         'rebalances':int(g.rebalance_reason.ne('').sum()),'risk_trigger_rebalances':int(g.rebalance_reason.eq('risk_trigger').sum()),
         'allocation_reviews':len(att),'skipped_by_band':int(att.action.eq('skipped_no_trade_band').sum()),
         'actual_etf_trade_days':int(trades_group.execution_date.nunique()),
         'maximum_reserve_gap_cad':float(g.reserve_gap_cad.max()),'unfunded_expense_cad':float(g.unfunded_withdrawal_cad.sum()),
         'average_cash_weight':float((g.cash_balance_cad/g.portfolio_value_cad.replace(0,np.nan)).mean())})
    metrics=pd.DataFrame(metrics);metrics.to_csv(out/'backtest_metrics.csv',index=False)
    # Matched comparisons are retained, even if unfavorable to AI.
    comp=[]
    for u in UNIVERSES:
        gm=metrics[metrics.universe==u].set_index('strategy');new=gm.loc['AI_Overlay']
        for reference in ['AI_Ridge','Markowitz','Diversified_Base','Anchored_Historical']:
            old=gm.loc[reference]
            comp.append({'universe':u,'new_strategy':'AI_Overlay','reference':reference,
                **{key+'_difference':float(new[key]-old[key]) for key in ['annualized_return','annualized_volatility','maximum_drawdown','total_trading_cost_cad','sharpe_using_zero_cash_return']},
                'new_has_higher_return':bool(new.annualized_return>old.annualized_return),
                'new_has_lower_volatility':bool(new.annualized_volatility<old.annualized_volatility),
                'new_has_smaller_drawdown':bool(new.maximum_drawdown>old.maximum_drawdown)})
    pd.DataFrame(comp).to_csv(out/'comparison_differences.csv',index=False)
    return history,metrics


def scenarios(engine,cfg,base,out):
    summary=[];details=[];c=copy.deepcopy(cfg['client']);a=cfg['implementation_assumptions']
    signal=engine.monthly.index[-1];fee=a['transaction_cost_bps_per_etf_dollar_traded']/10000
    for u,assets in UNIVERSES.items():
      for s in STRATEGIES:
        initial=base[(base.universe==u)&(base.strategy==s)].set_index('asset').loc[assets+['CASH'],'amount_cad'].to_numpy()
        for scenario in core.DEFAULT_SCENARIOS:
            h=initial.copy();before=float(h.sum());bw=h/before
            instant=np.array([scenario.get('instant_returns',{}).get(x,0.) for x in assets]+[0.]);h*=1+instant
            market_loss=before-float(h.sum());inflow=scenario.get('contribution_cad',0.)+scenario.get('future_surplus_cad',0.)
            # Process expense before future surplus to preserve the scenario chronology.
            h[-1]+=scenario.get('contribution_cad',0.)
            requested=scenario.get('emergency_withdrawal_cad',0.)
            if 'available_income_for_essentials_cad' in scenario:
                requested+=max(0,c['essential_monthly_expenses_cad']-scenario['available_income_for_essentials_cad'])
            h,actual,unfunded,sale_fee=core.withdraw_funds(h,requested,fee)
            h[-1]+=scenario.get('future_surplus_cad',0.)
            target=reserve_target(c);recovery=requested>0 and h[-1]<target-.005
            mu,cov,_=engine.estimate(signal,assets,s)
            mu+=np.array([scenario.get('monthly_mean_shifts',{}).get(x,0.) for x in assets])
            sd=np.sqrt(np.maximum(np.diag(cov),1e-18));corr=cov/np.outer(sd,sd)
            k=scenario.get('correlation_stress',0.);vm=scenario.get('volatility_multiplier',1.)
            cov=((1-k)*corr+k*np.ones_like(corr))*np.outer(sd*vm,sd*vm)
            pre=h.copy();floor=min(target,h[-1]) if recovery else target
            h,cost,info=allocate(engine,cfg,signal,u,s,h,c,floor,recovery=recovery,mu_override=mu,cov_override=cov)
            after=float(h.sum());w=h/after if after>0 else np.zeros_like(h)
            row={'universe':u,'strategy':s,'scenario':scenario['name'],'asof_date':str(signal.date()),
              'scenario_type':'assumptions_not_predictions','before_value_cad':before,'market_loss_cad':market_loss,
              'external_inflow_cad':inflow,'funded_withdrawal_cad':actual,'unfunded_expense_cad':unfunded,
              'emergency_sale_cost_cad':sale_fee,'rebalancing_cost_cad':cost,'after_value_cad':after,
              'cash_target_cad':target,'cash_after_rebalance_cad':float(h[-1]),'reserve_gap_cad':max(0,target-h[-1]),
              'action':info['action'],'estimated_annual_volatility_after':float(np.sqrt(w[:-1]@cov@w[:-1])*np.sqrt(12))}
            assert abs(after-(before-market_loss+inflow-actual-sale_fee-cost))<1e-4
            summary.append(row)
            for asset,b,aw,v,pv in zip(assets+['CASH'],bw,w,h,pre):
                details.append({**row,'asset':asset,'before_weight':b,'after_weight':aw,
                   'weight_change_percentage_points':(aw-b)*100,'after_amount_cad':v,
                   'post_shock_pre_rebalance_amount_cad':pv})
    pd.DataFrame(summary).to_csv(out/'scenario_summary.csv',index=False)
    pd.DataFrame(details).to_csv(out/'scenario_weights.csv',index=False)
    save(out/'scenario_assumptions_used.json',core.DEFAULT_SCENARIOS)



def evaluate_overlay_forecasts(engine,cfg,out):
    core.evaluate_forecasts(engine,out)
    f=pd.read_csv(out/'forecast_history.csv')
    alpha=cfg['overlay_assumptions']['ai_forecast_weight']
    f['blended_forecast']=(1-alpha)*f['historical_mean']+alpha*f['AI_Ridge']
    f.to_csv(out/'overlay_forecast_history.csv',index=False)
    rows=[]
    for asset,g in f.groupby('asset'):
        for method in ['AI_Ridge','historical_mean','blended_forecast']:
            error=g[method]-g.actual_next_month_return
            rows.append({'asset':asset,'forecast_method':method,'months':len(g),
                'RMSE':float(np.sqrt(np.mean(error**2))),'MAE':float(np.mean(np.abs(error)))})
    pd.DataFrame(rows).to_csv(out/'overlay_forecast_accuracy.csv',index=False)


def charts(history,base,out):
    colors={'AI_Ridge':'#B3B3B3','Markowitz':'#A85F18','Diversified_Base':'#719787','Anchored_Historical':'#72649E','AI_Overlay':'#1166A0'}
    if history is not None:
        fig,axes=plt.subplots(2,2,figsize=(12,8),sharex='col')
        for col,u in enumerate(UNIVERSES):
            for s in STRATEGIES:
                g=history[(history.universe==u)&(history.strategy==s)];dates=pd.to_datetime(g.date)
                wealth=(1+g.daily_net_return).cumprod();dd=wealth/wealth.cummax().clip(lower=1)-1
                axes[0,col].plot(dates,wealth,label=s,color=colors[s],lw=1.7 if s=='AI_Overlay' else 1.2)
                axes[1,col].plot(dates,dd*100,color=colors[s],lw=1.5 if s=='AI_Overlay' else 1.)
            axes[0,col].set_title(u+' | development comparison, 2019-2025')
            axes[0,col].set_ylabel('Net growth of CAD 1');axes[1,col].set_ylabel('Drawdown (%)')
            for ax in axes[:,col]:ax.grid(alpha=.15)
        axes[0,0].legend(fontsize=8);fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/'growth_and_drawdown.png',dpi=180);plt.close(fig)
    pivot=base[base.strategy.eq('AI_Overlay')].pivot(index='universe',columns='asset',values='weight').fillna(0).reindex(columns=ALL_ASSETS)
    ax=pivot.plot.bar(stacked=True,figsize=(8,4),color=['#325D88','#3F91B5','#82B6C6','#AFB9C6','#CCA854','#947695','#709B7D','#CE8D69','#E5E7EB'])
    ax.set_ylim(0,1);ax.set_ylabel('Total portfolio weight');ax.set_title('AI overlay historical snapshot | '+base.asof_date.iloc[0]);ax.legend(ncol=6,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.15))
    plt.tight_layout();plt.savefig(out/'improved_baseline_weights.png',dpi=180,bbox_inches='tight');plt.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path);parser.add_argument('--config',type=Path)
    parser.add_argument('--client-events',type=Path,help='Optional monthly client updates / one-off cash flows.')
    parser.add_argument('--stage',choices=['baseline','backtest','scenarios','all'],default='all')
    parser.add_argument('--outdir',type=Path,default=Path('portfolio_improved_results'))
    args=parser.parse_args();cfg=load_config(args.config);out=args.outdir;out.mkdir(parents=True,exist_ok=True)
    paths=[DEFAULT_DATA]
    data=args.data or next((p for p in paths if p.exists()),None)
    if data is None:raise FileNotFoundError('Place supplied workbook beside script or use --data PATH.')
    events=load_events(args.client_events)
    save(out/'config_used.json',cfg);save(out/'client_events_used.json',list(events.values()))
    daily,monthly=core.load_data(data);engine=ForecastEngine(daily,monthly,cfg)
    base=baseline(engine,cfg,out);history=None
    print('HISTORICAL SNAPSHOT AS OF',monthly.index[-1].date())
    print((100*base.pivot(index=['universe','strategy'],columns='asset',values='weight').fillna(0)).round(2).to_string())
    if args.stage in ['backtest','all']:
        history,metrics=backtest(engine,cfg,out,events)
        evaluate_overlay_forecasts(engine,cfg,out)
        print('\nDEVELOPMENT COMPARISON (same data/client/costs; not a fresh independent test)')
        print(metrics.to_string(index=False))
    if args.stage in ['scenarios','all']:scenarios(engine,cfg,base,out)
    charts(history,base,out)
    sources={'data':str(Path(data).name),'data_sha256':hashlib.sha256(Path(data).read_bytes()).hexdigest(),
      'new_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'preserved_original_sha256':hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
      'config_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
      'parameter_search_performed':False,'evaluation_status':'development reuse of an already examined historical period'}
    save(out/'run_manifest.json',sources)
    print('\nResults:',out.resolve())
    print('No automatic tax calculation; gross salary alone does not imply a cashflow. New assumptions remain research choices.')


if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError) as exc:raise SystemExit('MODEL INPUT ERROR: '+str(exc))
