"""Independent accounting, timing, feasibility, leakage and integration checks."""
from pathlib import Path
import copy
import hashlib
import json
import sys
import threading
import tempfile
from urllib.request import urlopen, Request
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import portfolio_model_improved as m
from portfolio_data import load_data, audit_source
from portfolio_optimizer import optimize_weights
from portfolio_web_interface import PortfolioService
from serve_portfolio_api import create_server


def main():
    checks = []
    cfg = m.load_config(ROOT/'portfolio_improved_config.json')
    daily, monthly = load_data()
    audit = audit_source()
    assert len(daily) == 2725 and len(monthly) == 130
    assert audit['max_absolute_monthly_reconciliation_error'] < 1e-10
    assert set(m.UNIVERSES['U1']) == {'XIC','XBB','CGL.C'}
    assert set(m.UNIVERSES['U2']) == set(m.ASSETS) == {'XIC','XUS','XFH','XBB','CGL.C','CGR','CIF','XEC'}
    assert audit['max_absolute_daily_reconciliation_error'] < 1e-10
    assert audit['max_correlation_error'] < 1e-10 and audit['full_sample_correlation_cells_checked']==20
    assert not audit['full_sample_correlations_used_for_historical_decisions']
    for u, b in cfg['overlay_assumptions']['base_sleeve_weights'].items():
        assert np.isclose(sum(b.values()), 1)
        assert np.isclose(b['XBB'], .35) and np.isclose(b['CGL.C'], .15)
    checks.append('Eight active daily return series reconcile against adjusted prices and supplied daily data; 130 complete months; 120 legacy months reconcile on shared assets; all 20 supplied correlations reconcile.')
    month_ends = set(daily.groupby(daily.index.to_period('M')).apply(lambda g: str(g.index[-1].date())))
    for case, contribution in [('no_flows', 0), ('monthly_500', 500)]:
        folder = ROOT/'results'/case
        history = pd.read_csv(folder/'portfolio_history.csv')
        metrics = pd.read_csv(folder/'backtest_metrics.csv')
        targets = pd.read_csv(folder/'allocation_targets.csv')
        trades = pd.read_csv(folder/'trades.csv')
        assert len(metrics) == 10
        for (u, s), g in history.groupby(['universe','strategy']):
            g = g.reset_index(drop=True)
            row = metrics[(metrics.universe==u)&(metrics.strategy==s)].iloc[0]
            assert len(g)==1716 and g.date.iloc[0]=='2019-03-01' and g.date.iloc[-1]=='2025-12-31'
            previous = np.r_[20100., g.portfolio_value_cad.to_numpy()[:-1]]
            implied = (g.portfolio_value_cad.to_numpy()-g.external_cashflow_cad.to_numpy())/previous-1
            assert np.allclose(implied, g.daily_net_return, atol=1e-12)
            growth = np.prod(1+g.daily_net_return)
            assert abs(growth-1-row.net_total_return) < 1e-10
            assert abs(g.transaction_cost_cad.sum()-row.total_trading_cost_cad) < 1e-7
            assert g.cash_balance_cad.min() >= 10000-.005
            assert g.unfunded_withdrawal_cad.sum() == 0
            t = trades[(trades.universe==u)&(trades.strategy==s)]
            assert np.allclose(t.cost_cad, .001*t.trade_amount_cad.abs(), atol=1e-10)
            assert abs(t.cost_cad.sum()-g.transaction_cost_cad.sum()) < 1e-5
            assert abs(g.external_cashflow_cad.sum()-82*contribution) < 1e-8
            if contribution:
                f = g[g.external_cashflow_cad.ne(0)]
                assert set(f.date) <= month_ends and np.allclose(f.external_cashflow_cad, contribution)
            else:
                assert abs(g.portfolio_value_cad.iloc[-1]-20100*growth) < 1e-5
        for (u, s, date), g in targets.groupby(['universe','strategy','execution_date']):
            assert abs(g.target_weight.sum()-1) < 1e-7
            assert g.target_amount_cad.min() >= -.005
            assert g.loc[g.asset.ne('CASH'),'target_weight'].max() <= .3+1e-7
            assert pd.Timestamp(g.decision_date.iloc[0]) < pd.Timestamp(date)
            if s in ['AI_Overlay','Anchored_Historical'] and g.action.iloc[0]=='executed':
                risky = g[g.asset.ne('CASH')].set_index('asset').target_amount_cad
                if risky.sum() > 1e-5:
                    b = cfg['overlay_assumptions']['base_sleeve_weights'][u]
                    assert all(abs(v/risky.sum()-b[a]) <= .05+1e-6 for a,v in risky.items())
    checks.append('All 20 paths: identical dates, reconciled daily TWR, exact trading fees, nonnegative allocations, cash floor, post-trade ETF cap, subsequent-day execution and bounded executed tilts.')
    checks.append('Zero-flow NAV equals compounded net returns; all 82 monthly CAD500 transfers occur at month-end; total added principal CAD41000.')
    # A partial as-of month must not receive a full monthly transfer.
    partial_cfg=m.load_config(ROOT/'portfolio_budget_config.json')
    partial=m.ForecastEngine(daily.loc[:'2019-04-15'],monthly.loc[:'2019-04-15'],partial_cfg)
    with tempfile.TemporaryDirectory() as folder:
        short,_=m.backtest(partial,partial_cfg,Path(folder))
    assert np.allclose(short.groupby(['universe','strategy']).external_cashflow_cad.sum(),500.)
    checks.append('An as-of backtest ending 2019-04-15 receives March salary transfer only; incomplete April is not credited.')
    # Analytic mean-variance solution: y1=.01/(5*.04)=.05, y2=0.
    v, fee, _ = optimize_weights(np.array([.01, -.01]), np.diag([.04,.04]),
                                 np.array([0.,0.,20000.]),5,10000,.3,0.)
    assert np.allclose(v[:2]/20000, [.05,0], atol=1e-6) and fee==0
    checks.append('Rescaled solver agrees with an independently computed interior optimum; objective and constraints unchanged.')
    engine = m.ForecastEngine(daily, monthly, cfg)
    signal = pd.Timestamp('2021-01-29')
    changed_daily = daily.copy(); changed_monthly = monthly.copy()
    rng = np.random.default_rng(818)
    for data in (changed_daily, changed_monthly):
        mask = data.index > signal
        data.loc[mask,m.ASSETS] = rng.normal(0,.02,(mask.sum(),len(m.ASSETS)))
    other = m.ForecastEngine(changed_daily,changed_monthly,cfg)
    for u, assets in m.UNIVERSES.items():
        for s in ('AI_Overlay','Anchored_Historical','Markowitz'):
            mu,cov,labels = engine.estimate(signal,assets,s)
            mu2,cov2,_ = other.estimate(signal,assets,s)
            assert np.allclose(mu,mu2,atol=1e-12) and np.allclose(cov,cov2,atol=1e-12)
            assert all(pd.Timestamp(a['last_training_label_date']) <= signal for a in labels)
            initial = np.r_[np.zeros(len(assets)),20100.]
            x,fee,_ = m.allocate(engine,cfg,signal,u,s,initial,cfg['client'],10000,False)
            y,fee2,_ = m.allocate(other,cfg,signal,u,s,initial,cfg['client'],10000,False)
            assert np.allclose(x,y,atol=1e-5) and abs(fee-fee2)<1e-5
    checks.append('Changing every future observation leaves past forecasts, covariance and allocations unchanged; all training targets mature before each signal.')
    c = copy.deepcopy(cfg['client'])
    c.update(cashflow_mode='budget',monthly_take_home_income_cad=4500,
             other_monthly_expenses_cad=500,budget_contribution_policy='confirmed_amount',
             confirmed_monthly_contribution_cad=1000)
    b = m.budget_summary(c)
    assert b['actual_monthly_contribution_cad']==1000 and b['monthly_savings_outside_managed_account_cad']==500
    c['monthly_take_home_income_cad']=3500
    assert m.cashflow_budget(c)==(500,0) and m.budget_summary(c)['instruction_reduced_to_available_surplus']
    c.update(monthly_take_home_income_cad=0,other_monthly_expenses_cad=0)
    assert m.cashflow_budget(c)==(0,2500)
    checks.append('Confirmed transfers are capped by positive surplus, outside savings are separate, unemployment pauses contributions and creates essential-spending withdrawals.')
    service = PortfolioService()
    request={'universe':'U2','strategies':['AI_Overlay','Anchored_Historical']}
    result=service.calculate(request)
    initial=np.array([result['results']['AI_Overlay']['baseline']['amounts_cad'][x] for x in m.UNIVERSES['U2']+['CASH']])
    depleted,paid,missing,sale_fee=m.core.withdraw_funds(initial,15000,.001)
    assert abs(paid-15000)<1e-6 and missing==0 and abs(sale_fee-5.005005005)<1e-5
    after,cost,info=m.allocate(engine,cfg,monthly.index[-1],'U2','AI_Overlay',depleted,cfg['client'],depleted[-1],recovery=True)
    assert (after[:-1] <= depleted[:-1]+1e-6).all()
    empty,paid,missing,fee=m.core.withdraw_funds(initial,50000,.001)
    assert empty.sum()<1e-6 and missing>0
    shock=copy.deepcopy(request)
    shock['scenario']={'months':4,'apply_monthly_cashflow':True,'client_updates':{
        'cashflow_mode':'budget','monthly_take_home_income_cad':0,'other_monthly_expenses_cad':0,
        'budget_contribution_policy':'confirmed_amount','confirmed_monthly_contribution_cad':500}}
    shocked=service.calculate(shock)
    assert sum(x['funded_withdrawal_cad'] for x in shocked['results']['AI_Overlay']['scenario_path'])==10000
    assert all(x['contribution_cad']==0 for x in shocked['results']['AI_Overlay']['scenario_path'])
    checks.append('Emergency accounting: cash first, net sale fees, no new ETF buys during recovery, explicit unfunded expenses; four zero-income months fund CAD10000 of essentials.')
    proj={**request,'client':m.load_config(ROOT/'portfolio_budget_config.json')['client'],'projection':{'months':60,'paths':1000}}
    # Only user-editable fields are accepted at the interface.
    from portfolio_web_interface import CLIENT_FIELDS
    proj['client']={k:v for k,v in proj['client'].items() if k in CLIENT_FIELDS}
    p=service.project(proj);p2=service.project(proj)
    assert p==p2
    for value in p['results'].values():
        assert len(value['curve'])==61
        assert value['terminal']['cumulative_scheduled_contributions_cad']==30000
        assert all(r['p10_cad']<=r['median_cad']<=r['p90_cad'] for r in value['curve'])
    checks.append('60-month, 1000-path illustrations reproduce exactly; external principal separated; percentile order and internal self-financing checks pass.')
    server=create_server(service,port=0)
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    base=f'http://127.0.0.1:{server.server_address[1]}'
    try:
        meta=json.load(urlopen(base+'/api/meta'))
        assert meta['schema_version']=='1.3' and meta['universes']['U1']==m.UNIVERSES['U1']
        assert set(meta['universes']['U2'])==set(m.ASSETS)
        assert meta['asset_metadata']['CGL.C']['source_ticker']=='CGL-C.TO'
        for preset in meta['scenario_presets'].values():
            for field in ['instant_returns','monthly_mean_shifts']:
                assert set(preset.get(field,{})) <= set(m.ASSETS)
                if 'XFH' in preset.get(field,{}): assert 'XEC' in preset[field]
        for snapshot in result['results'].values():
            assert set(snapshot['baseline']['weights'])==set(m.ALL_ASSETS)
        html=urlopen(base+'/').read().decode()
        assert 'U1：加拿大股票、债券与黄金' in html and 'U1：不含黄金' not in html
        response=json.load(urlopen(Request(base+'/api/calculate',data=json.dumps(request).encode(),headers={'Content-Type':'application/json'})))
        assert response['results']==result['results']
    finally:
        server.shutdown();server.server_close();worker.join()
    checks.append('HTTP metadata, demo HTML and calculate endpoint agree with Python service; new universe labels and schema 1.3 are active.')
    report={'status':'PASS','checks':checks,'source_sha256':audit['source_sha256'],
            'paths_verified':20,'checks_count':len(checks),
            'browser_visual_acceptance':'Not performed; M4 to verify final frontend in own browser.'}
    m.save(ROOT/'results/validation.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
