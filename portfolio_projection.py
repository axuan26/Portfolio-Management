"""Fast, reproducible illustrations; not a long-horizon Ridge forecast.

Joint historical three-month blocks preserve cross-ETF realized co-movement.
Only complete months known at asof are sampled. Current ETF mix and the
fraction of surplus capital deployed are held fixed; monthly mechanical
rebalancing, current cash floor, per-ETF caps, band and fees are applied.
The forecasting/optimization model is NOT retrained along simulated paths.
"""
import copy
import math
import numpy as np
import pandas as pd


def rebalance_paths(h,mix,deployment,reserve,cap,fee,band,recovering):
    """Self-financing vectorized trades, with cash-first recovery/cap repair."""
    nav=h.sum(axis=1);old=h[:,:-1].copy();cost=np.zeros(len(h))
    for _ in range(60):
        after=np.maximum(0.,nav-cost)
        budget=np.maximum(0.,after-reserve)*deployment
        risky=np.minimum(budget[:,None]*mix,cap*after[:,None])
        repair=np.minimum(old,cap*after[:,None])
        risky=np.where(recovering[:,None],repair,risky)
        new=fee*np.abs(risky-old).sum(axis=1)
        if np.max(np.abs(new-cost))<1e-9:
            cost=new;break
        cost=new
    after=np.maximum(0.,nav-cost)
    budget=np.maximum(0.,after-reserve)*deployment
    risky=np.minimum(budget[:,None]*mix,cap*after[:,None])
    risky=np.where(recovering[:,None],np.minimum(old,cap*after[:,None]),risky)
    cost=fee*np.abs(risky-old).sum(axis=1)
    result=np.column_stack([risky,nav-risky.sum(axis=1)-cost])
    before_w=np.divide(h,nav[:,None],out=np.zeros_like(h),where=nav[:,None]>1e-10)
    value=result.sum(axis=1)
    after_w=np.divide(result,value[:,None],out=np.zeros_like(result),where=value[:,None]>1e-10)
    change=np.abs(after_w-before_w).max(axis=1)
    cap_breach=(before_w[:,:-1]>cap+1e-7).any(axis=1)
    reserve_breach=h[:,-1]<reserve-.005
    cash_only=(old.sum(axis=1)<1e-8)&(nav>reserve+.005)
    skip=(change<band)&~cap_breach&~reserve_breach&~cash_only&~recovering
    result[skip]=h[skip];cost[skip]=0.
    if result.min() < -.001:raise AssertionError('Projection has negative holdings.')
    result=np.maximum(result,0.)
    if not np.allclose(result.sum(axis=1)+cost,nav,atol=1e-5):
        raise AssertionError('Projection rebalance accounting mismatch.')
    return result,cost


def simulate(initial,returns,mix,deployment,contribution,withdrawal,reserve,cap,fee,band):
    """returns shape=(paths,months,ETFs); no future information/AI refits."""
    paths,months,_=returns.shape
    h=np.tile(np.asarray(initial,float),(paths,1))
    values=[h.sum(axis=1).copy()];cash=[h[:,-1].copy()]
    total_fees=np.zeros(paths);total_unfunded=np.zeros(paths);any_unfunded=np.zeros(paths,dtype=bool)
    recovery=h[:,-1]<reserve-.005
    rows=[]
    for t in range(months):
        before=h.sum(axis=1).copy()
        h[:,:-1]*=1+returns[:,t,:]
        market=h.sum(axis=1)-before
        h[:,-1]+=contribution
        cash_payment=np.minimum(h[:,-1],withdrawal);h[:,-1]-=cash_payment
        need=withdrawal-cash_payment;old_risky=h[:,:-1].sum(axis=1)
        sold=np.minimum(old_risky,need/(1-fee))
        factor=1-np.divide(sold,old_risky,out=np.zeros(paths),where=old_risky>1e-12)
        h[:,:-1]*=factor[:,None]
        sale_fee=fee*sold;funded=cash_payment+sold-sale_fee
        unfunded=np.maximum(0.,withdrawal-funded)
        recovery|=withdrawal>0
        recovery[h[:,-1]>=reserve-.005]=False
        h,reb_fee=rebalance_paths(h,mix,deployment,reserve,cap,fee,band,recovery)
        total_fees+=sale_fee+reb_fee;total_unfunded+=unfunded;any_unfunded|=unfunded>.005
        after=h.sum(axis=1)
        if not np.allclose(after,before+market+contribution-funded-sale_fee-reb_fee,atol=1e-5):
            raise AssertionError('Projection cashflow accounting mismatch.')
        values.append(after.copy());cash.append(h[:,-1].copy())
        rows.append({'month_index':t+1,'mean_market_change_cad':float(market.mean()),
          'scheduled_contribution_cad':contribution,'requested_withdrawal_cad':withdrawal,
          'mean_funded_withdrawal_cad':float(funded.mean()),'mean_unfunded_withdrawal_cad':float(unfunded.mean()),
          'mean_trading_cost_cad':float((sale_fee+reb_fee).mean())})
    return np.asarray(values).T,np.asarray(cash).T,total_fees,total_unfunded,any_unfunded,rows


def project_account(service,payload):
    from portfolio_web_interface import checked_object,clean_json,update_client
    import portfolio_model_improved as model
    checked_object(payload,'请求')
    request=copy.deepcopy(payload);options=request.pop('projection',{})
    checked_object(options,'projection')
    if set(options)-{'months','paths'}:raise ValueError('projection仅支持months和paths。')
    u,strategies,asof,client,scenario=service._request(request)
    months=options.get('months',int(round(client['baseline_horizon_years']*12)))
    paths=options.get('paths',int(service.config['implementation_assumptions']['projection_paths']))
    if isinstance(months,bool) or not isinstance(months,int) or not 1<=months<=120:
        raise ValueError('投影months必须为1至120的整数。')
    if isinstance(paths,bool) or not isinstance(paths,int) or not 200<=paths<=5000:
        raise ValueError('投影paths必须为200至5000的整数。')
    calculated=service.calculate(request)
    effective=update_client(client,scenario['client_updates']) if scenario else client
    budget=model.budget_summary(effective);contribution,withdrawal=model.cashflow_budget(effective)
    assets=model.UNIVERSES[u]
    history=service.monthly.loc[:asof,assets].tail(120)
    if len(history)<36:raise ValueError('投影需要至少36个已知完整月收益。')
    a=service.config['implementation_assumptions'];o=service.config['overlay_assumptions']
    block=int(a['projection_block_months']);seed=int(a['random_seed'])
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,len(history)-block+1,size=(paths,math.ceil(months/block)))
    indices=(starts[:,:,None]+np.arange(block)).reshape(paths,-1)[:,:months]
    sampled=history.to_numpy()[indices]
    fee=a['transaction_cost_bps_per_etf_dollar_traded']/10000
    reserve=model.reserve_target(effective);result={}
    elapsed=scenario['months'] if scenario else 0
    for strategy in strategies:
        allocation=calculated['results'][strategy]
        snap=allocation['after_scenario'] or allocation['baseline']
        initial=np.array([snap['amounts_cad'][x] for x in assets+['CASH']])
        risky=float(initial[:-1].sum());available=max(0.,float(initial.sum())-reserve)
        if risky>1e-8:
            mix=initial[:-1]/risky;deployment=min(1.,risky/max(available,1e-8))
        else:
            mix=np.array([o['base_sleeve_weights'][u][x] for x in assets])
            deployment=1. if initial.sum()<reserve+.005 else 0.
        band=o['no_trade_band_total_weight'] if strategy in model.NEW_STRATEGIES else 0.
        values,cash,costs,unfunded,any_unfunded,audit=simulate(initial,sampled,mix,deployment,
            contribution,withdrawal,reserve,a['maximum_single_etf_weight'],fee,band)
        curve=[]
        for t in range(months+1):
            p10,p50,p90=np.quantile(values[:,t],[.1,.5,.9])
            curve.append({'month_index':t,'calendar_month':str((asof.to_period('M')+elapsed+t)),
              'p10_cad':float(p10),'median_cad':float(p50),'p90_cad':float(p90),
              'mean_cad':float(values[:,t].mean()),'median_cash_cad':float(np.median(cash[:,t])),
              'cumulative_scheduled_contributions_cad':t*contribution,
              'cumulative_requested_withdrawals_cad':t*withdrawal})
        terminal=curve[-1]
        result[strategy]={'starting_account_value_cad':float(initial.sum()),
          'starting_cash_cad':float(initial[-1]),'cash_target_cad':reserve,
          'fixed_etf_mix':dict(zip(assets,mix.tolist())),
          'surplus_capital_deployment_fraction':deployment,'curve':curve,
          'terminal':{**terminal,'mean_future_trading_cost_cad':float(costs.mean()),
            'mean_unfunded_withdrawals_cad':float(unfunded.mean()),
            'fraction_paths_with_unfunded_withdrawals':float(any_unfunded.mean()),
            'fraction_paths_terminal_cash_below_target':float(np.mean(cash[:,-1]<reserve-.005))},
          'monthly_accounting_audit':audit}
    return clean_json({'schema_version':'1.3','currency':'CAD','universe':u,
      'asof_date':str(asof.date()),'months':months,'paths':paths,'seed':seed,
      'method':'historical_joint_block_bootstrap_current_mix_and_surplus_deployment',
      'historical_sample':{'first_month':str(history.index[0].date()),'last_month':str(history.index[-1].date()),
        'observations':len(history),'block_months':block},
      'client_inputs_used':effective,'budget':budget,'results':result,
      'starts_after_scenario':scenario is not None,'scenario_assumptions_used':scenario,
      'notes_cn':['这是管理账户未来金额的假设估算，不是保证收益、个人总财富或贷款净财富。',
        '共同抽取历史三个月区块，保持当期ETF之间的共同变动；只用asof日前完整月份。',
        '固定当前ETF构成及超出现金目标资金的部署比例，按月机械再平衡、扣费并执行现金和单ETF上限。',
        '不会逐月重新训练Ridge或重做AI择时；与真实模型未来运行结果可能不同。',
        '未来税后预算、确认投入、A和应急金目标保持不变；月末转入，欠款先由账户现金支付。',
        'p10/median/p90为历史重抽样分布的分位数，不是保证区间，也不是统计置信区间。',
        '账户外储蓄、贷款余额变化、税收、通胀和现金利息不包含在金额中。',
        '若选择冲击，先完整运行冲击路径，再从该路径末端和更新后的预算开始未来估算；冲击不重复施加。']})
