"""One command: both cases, exports and meaningful verification.
Usage: python run_model.py
"""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
for config,case,stage in [('portfolio_improved_config.json','no_flows','all'),
                          ('portfolio_budget_config.json','monthly_500','backtest')]:
    subprocess.run([sys.executable,str(ROOT/'portfolio_model_improved.py'),
        '--config',str(ROOT/config),'--stage',stage,'--outdir',str(ROOT/'results'/case)],
        cwd=ROOT,check=True)
subprocess.run([sys.executable,str(ROOT/'build_outputs.py')],cwd=ROOT,check=True)
subprocess.run([sys.executable,str(ROOT/'tests/verify_model.py')],cwd=ROOT,check=True)
