"""Produce compact presentation/benchmark exports and current API examples."""
from pathlib import Path
import copy
import json
import numpy as np
import pandas as pd
import portfolio_model_improved as model
from portfolio_data import audit_source, load_data
from portfolio_web_interface import PortfolioService, CLIENT_FIELDS

ROOT=Path(__file__).resolve().parent
MAIN=['AI_Overlay','Anchored_Historical','Diversified_Base']
LABELS={'AI_Overlay':'AI小幅调整','Anchored_Historical':'相同约束，不用AI',
        'Diversified_Base':'固定分散配置','Markowitz':'普通Markowitz','AI_Ridge':'原始纯Ridge'}


def main():
    out=ROOT/'results';out.mkdir(exist_ok=True)
    audit=audit_source();model.save(out/'data_audit.json',audit)
    daily,monthly=load_data()
    daily.to_csv(ROOT/'data/daily_returns_cad.csv',index_label='date')
    monthly.to_csv(ROOT/'data/monthly_returns_cad.csv',index_label='date')
    rows=[]
    for case in ['no_flows','monthly_500']:
        met=pd.read_csv(out/case/'backtest_metrics.csv')
        met['case']=case;met['strategy_cn']=met.strategy.map(LABELS)
        history=pd.read_csv(out/case/'portfolio_history.csv')
        flows=history.groupby(['universe','strategy']).external_cashflow_cad.sum()
        met['external_contributions_cad']=[flows.loc[u,s] for u,s in zip(met.universe,met.strategy)]
        met['initial_plus_contributions_cad']=20100+met.external_contributions_cad
        met['account_gain_over_deposited_principal_cad']=met.ending_portfolio_value_cad-met.initial_plus_contributions_cad
        rows.append(met)
        # Same calendar intervals and after-cost time-weighted returns for M5.
        history['date']=pd.to_datetime(history.date)
        netmonthly=[]
        for (u,s,period),g in history.groupby(['universe','strategy',history.date.dt.to_period('M')]):
            netmonthly.append({'universe':u,'strategy':s,'month':str(period),
                'last_trading_date':str(g.date.max().date()),'monthly_net_time_weighted_return':float((1+g.daily_net_return).prod()-1),
                'external_cashflow_cad':float(g.external_cashflow_cad.sum()),
                'month_end_account_value_cad':float(g.portfolio_value_cad.iloc[-1])})
        pd.DataFrame(netmonthly).to_csv(out/case/'monthly_net_returns_for_member5.csv',index=False)
    allmetrics=pd.concat(rows,ignore_index=True)
    allmetrics.to_csv(out/'all_metrics_with_principal.csv',index=False)
    allmetrics[allmetrics.strategy.isin(MAIN)].to_csv(out/'presentation_metrics.csv',index=False)
    service=PortfolioService()
    budget=model.load_config(ROOT/'portfolio_budget_config.json')['client']
    request={'universe':'U2','strategies':['AI_Overlay','Anchored_Historical','Markowitz'],
             'client':{k:v for k,v in budget.items() if k in CLIENT_FIELDS}}
    model.save(ROOT/'web_examples/request_confirmed_contribution.json',request)
    model.save(ROOT/'web_examples/request_baseline.json',{'universe':'U2','strategies':MAIN})
    projection={**copy.deepcopy(request),'projection':{'months':60,'paths':1000}}
    model.save(ROOT/'web_examples/request_projection.json',projection)
    p=service.project(projection)
    model.save(out/'five_year_illustration.json',p)
    terminals=[]
    for s,v in p['results'].items():
        terminals.append({'strategy':s,**v['terminal']})
    pd.DataFrame(terminals).to_csv(out/'five_year_illustration_summary.csv',index=False)
    model.save(ROOT/'web_examples/example_projection_response.json',p)
    calc=service.calculate(request)
    model.save(ROOT/'web_examples/example_calculate_response.json',calc)
    model.save(ROOT/'web_examples/example_metadata.json',service.metadata())
    # Illustrative unemployment is a budget exercise with zero market returns;
    # historical Covid market losses remain in the actual 2020 backtest.
    unemployment={'universe':'U2','strategies':['AI_Overlay','Anchored_Historical'],
      'client':request['client'],'scenario':{'months':4,'apply_monthly_cashflow':True,
        'client_updates':{'monthly_take_home_income_cad':0,'other_monthly_expenses_cad':0}}}
    model.save(ROOT/'web_examples/request_four_month_unemployment.json',unemployment)
    r=service.calculate(unemployment)
    model.save(out/'four_month_unemployment.json',r)
    flat=[]
    for s,v in r['results'].items():
        for step in v['scenario_path']:
            flat.append({'strategy':s,'month':step['month_index'],
                'portfolio_value_cad':step['portfolio_value_cad'],
                'cash_cad':step['amounts_cad']['CASH'],'reserve_gap_cad':step['reserve_gap_cad'],
                'actual_contribution_cad':step['contribution_cad'],
                'funded_withdrawal_cad':step['funded_withdrawal_cad'],
                'unfunded_expense_cad':step['unfunded_expense_cad'],'action':step['action']})
    pd.DataFrame(flat).to_csv(out/'four_month_unemployment.csv',index=False)
    print('Presentation, principal, benchmark exports and current schema examples written.')


if __name__=='__main__':main()
