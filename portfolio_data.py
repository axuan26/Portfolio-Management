"""Final universe. Source prices stay read-only; stale worksheet labels are ignored.

Use adjusted_close_cad, derive all active returns, and reconcile independently
against correlation_daily_returns. Full-sample correlation tables are audit
evidence only and never enter historical portfolio decisions.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / 'data' / 'model_source.xlsx'
ASSETS = ['XIC', 'XUS', 'XFH', 'XBB', 'CGL.C', 'CGR', 'CIF', 'XEC']
ALL_ASSETS = ASSETS + ['CASH']
UNIVERSES = {'U1': ['XIC', 'XBB', 'CGL.C'], 'U2': ASSETS.copy()}
BASE_WEIGHTS = {
    'U1': {'XIC': .50, 'XBB': .35, 'CGL.C': .15},
    'U2': {'XIC': .15, 'XUS': .15, 'XFH': .05, 'XBB': .35,
           'CGL.C': .15, 'CGR': .05, 'CIF': .05, 'XEC': .05},
}
ASSET_METADATA = {
    'XIC': {'label_cn': '加拿大股票', 'source_ticker': 'XIC.TO'},
    'XUS': {'label_cn': '美国股票', 'source_ticker': 'XUS.TO', 'replaces': 'XSP; different fund, not a symbol alias'},
    'XFH': {'label_cn': '发达市场股票（CAD对冲）', 'source_ticker': 'XFH.TO'},
    'XBB': {'label_cn': '加拿大债券', 'source_ticker': 'XBB.TO'},
    'CGL.C': {'label_cn': '黄金（未对冲份额）', 'source_ticker': 'CGL-C.TO', 'replaces': 'CGL; different share class, not a symbol alias'},
    'CGR': {'label_cn': '上市房地产', 'source_ticker': 'CGR.TO'},
    'CIF': {'label_cn': '上市基础设施', 'source_ticker': 'CIF.TO'},
    'XEC': {'label_cn': '新兴市场股票', 'source_ticker': 'XEC.TO'},
    'CASH': {'label_cn': '账户现金', 'source_ticker': None, 'nominal_return_assumption': 0.},
}


def check_frame(frame, name):
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError(f'{name}: dates must be sorted and unique.')
    if frame.index.hasnans or frame.isna().any().any() or not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f'{name}: missing or nonfinite values.')


def read_prices(path):
    prices = pd.read_excel(path, sheet_name='adjusted_close_cad', index_col='date',
                           parse_dates=True, engine='openpyxl')[ASSETS].astype(float)
    check_frame(prices, 'adjusted prices')
    if (prices <= 0).any().any():
        raise ValueError('Adjusted prices must be positive.')
    declared = pd.read_excel(path, sheet_name='universes', engine='openpyxl')
    if set(declared.universe) != set(UNIVERSES):
        raise ValueError('Unexpected universe labels.')
    for u, assets in UNIVERSES.items():
        given = declared.loc[declared.universe.eq(u), 'asset']
        if given.duplicated().any() or set(given) != set(assets + ['CASH']):
            raise ValueError(f'Workbook universe {u} disagrees with model.')
    return prices


def load_data(path=DEFAULT_DATA):
    path = Path(path)
    if path.suffix.lower() == '.csv':
        daily = pd.read_csv(path, index_col='date', parse_dates=True)[ALL_ASSETS].astype(float)
        check_frame(daily, 'daily returns')
        if (daily < -1).any().any() or (daily.CASH != 0).any():
            raise ValueError('Invalid returns or nonzero CASH series.')
        monthly = (1 + daily).groupby(daily.index.to_period('M')).prod() - 1
        ends = daily.groupby(daily.index.to_period('M')).apply(lambda x: x.index[-1])
        monthly.index = pd.DatetimeIndex(ends.values)
        return daily, monthly.iloc[1:]
    prices = read_prices(path)
    daily = prices.pct_change(fill_method=None).iloc[1:]
    daily['CASH'] = 0.
    endpoints = prices.groupby(prices.index.to_period('M')).tail(1)
    monthly = endpoints.pct_change(fill_method=None).iloc[1:]
    monthly['CASH'] = 0.
    compounded = (1 + daily).groupby(daily.index.to_period('M')).prod() - 1
    for date, row in monthly.iterrows():
        if not np.allclose(row, compounded.loc[date.to_period('M'), ALL_ASSETS], atol=1e-10, rtol=0):
            raise ValueError('Derived daily/monthly reconciliation failed.')
    supplied_daily = pd.read_excel(path, sheet_name='correlation_daily_returns',
        index_col='date', parse_dates=True, engine='openpyxl')[ASSETS].astype(float)
    check_frame(supplied_daily, 'supplied active daily returns')
    if not supplied_daily.index.equals(daily.index) or not np.allclose(supplied_daily,daily[ASSETS],atol=1e-10,rtol=0):
        raise ValueError('Active daily returns disagree with adjusted prices.')
    # Old monthly table lacks XUS/CGL.C/XEC. Validate its shared assets only.
    supplied = pd.read_excel(path, sheet_name='returns_monthly_cad', index_col='date',
                             parse_dates=True, engine='openpyxl')
    shared = [a for a in ALL_ASSETS if a in supplied]
    supplied = supplied[shared].astype(float)
    check_frame(supplied, 'legacy shared monthly returns')
    if not supplied.index.isin(monthly.index).all() or not np.allclose(
            supplied, monthly.loc[supplied.index,shared],atol=1e-10,rtol=0):
        raise ValueError('Legacy shared monthly returns disagree with prices.')
    return daily[ALL_ASSETS], monthly[ALL_ASSETS]


def audit_source(path=DEFAULT_DATA):
    daily, monthly = load_data(path)
    supplied = pd.read_excel(path,sheet_name='returns_monthly_cad',index_col='date',parse_dates=True,engine='openpyxl')
    shared=[a for a in ALL_ASSETS if a in supplied]
    residual=float((monthly.loc[supplied.index,shared]-supplied[shared]).abs().max().max())
    raw = pd.read_excel(path,sheet_name='correlation_daily_returns',index_col='date',parse_dates=True,engine='openpyxl')
    supplied_corr=pd.read_excel(path,sheet_name='daily_return_correlations',engine='openpyxl').iloc[:4].set_index('ETF')
    pairs=[]
    for a in ['XUS','CGL.C','XEC','CMR']:
        for b in ['XIC','XFH','XBB','CGR','CIF']:
            pairs.append(abs(float(raw[a].corr(raw[b]))-float(supplied_corr.loc[a,b])))
    if max(pairs)>1e-10:raise ValueError('Supplied full-sample correlation audit failed.')
    return {
        'status':'ACTIVE_FINAL_UNIVERSES_NUMERIC_CHECKS_PASSED',
        'source_file':str(Path(path).name),
        'source_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        'price_field':'adjusted_close_cad; CAD distribution/split-adjusted per supplied source notes',
        'universes':{u:x+['CASH'] for u,x in UNIVERSES.items()},
        'daily_observations':len(daily),'daily_start':str(daily.index[0].date()),'daily_end':str(daily.index[-1].date()),
        'complete_months':len(monthly),'monthly_start':str(monthly.index[0].date()),'monthly_end':str(monthly.index[-1].date()),
        'active_asset_count':len(ASSETS),'supplied_daily_assets_reconciled':ASSETS,
        'max_absolute_daily_reconciliation_error':float((raw[ASSETS]-daily[ASSETS]).abs().max().max()),
        'supplied_months_reconciled':len(supplied),'legacy_monthly_assets_checked':shared,
        'max_absolute_monthly_reconciliation_error':residual,
        'full_sample_correlation_cells_checked':len(pairs),'max_correlation_error':max(pairs),
        'full_sample_correlations_used_for_historical_decisions':False,
        'inactive_assets':['XSP','CGL','CMR','NGPE'],
        'cash_policy':'CASH remains a zero-return balance. CMR is a correlation candidate, absent from both declared universes.',
        'base_policy':'U1 unchanged percentages with new gold class. U2 replaces XSP with XUS and CGL with CGL.C; split previous XFH 10% into XFH5% and XEC5%. All remaining anchor percentages unchanged.',
        'remaining_documentation':[
            'Readme, etf_list, returns_daily_cad, returns_monthly_cad and monthly_summary contain legacy fields. They do not define active universes.',
            'XUS/CGL.C/XEC are new source series, never aliases for the old hedged series.',
            'New source notes specify Yahoo adjusted prices and CGL.C unhedged share class. Raw vendor extracts for some additions remain absent.',
            'CGR/CIF retained from the existing supplied workbook; carry forward the external provenance limitation.'
        ],'source_modified':False,
    }


def configure_legacy_engine(core):
    """Keep original source unchanged, supply final inputs in memory."""
    core.ASSETS=ASSETS;core.ALL_ASSETS=ALL_ASSETS;core.UNIVERSES=UNIVERSES;core.load_data=load_data
    extra={
        'AI_expectations_rise':({'CGR':.01,'CIF':.015},{}),
        'AI_correction':({'CGR':-.12,'CIF':-.08},{'CGR':-.002,'CIF':-.0015}),
        'Geopolitical_crisis':({'CGR':-.25,'CIF':-.18},{'CGR':-.004,'CIF':-.003}),
    }
    for scenario in core.DEFAULT_SCENARIOS:
        for key in ['instant_returns','monthly_mean_shifts']:
            values=scenario.get(key,{})
            if 'XSP' in values:values['XUS']=values.pop('XSP')
            if 'CGL' in values:values['CGL.C']=values.pop('CGL')
            if 'XFH' in values:values['XEC']=values['XFH']
        if scenario['name'] in extra:
            instant,shifts=extra[scenario['name']]
            scenario.setdefault('instant_returns',{}).update(instant)
            scenario.setdefault('monthly_mean_shifts',{}).update(shifts)
