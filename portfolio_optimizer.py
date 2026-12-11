"""The original convex mean-variance problem, with stable numerical scaling.

No change to utility, fee rate or constraints. Asset-set expansion exposed
SLSQP line-search/feasibility sensitivity at the legacy objective scale 10000.
Use scales 100 then 10 for numerical retries, and verify actual dollar fees.
"""
import numpy as np
from scipy.optimize import minimize


def optimize_weights(mu, cov, holdings, A, cash_floor, cap, cost_rate):
    holdings = np.asarray(holdings, dtype=float)
    total = float(holdings.sum()); n = len(mu)
    if total <= 1e-8:
        return holdings.copy(), 0., {'solver': 'empty_account'}
    old = holdings[:-1] / total
    floor = min(float(cash_floor), max(0., total - cost_rate * float(holdings[:-1].sum())))
    cov = (cov + cov.T) / 2
    if np.linalg.eigvalsh(cov).min() < -1e-10:
        raise ValueError('Covariance is not PSD.')
    matrix = [np.r_[-np.ones(n), -np.full(n, cost_rate)]]
    rhs = [-(1 - floor / total)]
    for i in range(n):
        row = np.zeros(2*n); row[i] = -1; row[n+i] = 1
        matrix.append(row); rhs.append(-old[i])
        row = np.zeros(2*n); row[i] = 1; row[n+i] = 1
        matrix.append(row); rhs.append(old[i])
        row = np.r_[np.zeros(n), -np.full(n, cap*cost_rate)]; row[i] = -1
        matrix.append(row); rhs.append(-cap)
    matrix = np.asarray(matrix); rhs = np.asarray(rhs)
    constraints = [{'type': 'ineq', 'fun': lambda z: matrix@z-rhs, 'jac': lambda z: matrix}]
    solution = None
    for scale in (100., 10., 1.):
        def objective(z):
            y = z[:n]
            return scale * (.5*A*float(y@cov@y) - float(mu@y) + cost_rate*float(z[n:].sum()))
        def gradient(z):
            return scale * np.r_[A*cov@z[:n]-mu, np.full(n, cost_rate)]
        result = minimize(objective, np.r_[np.zeros(n), old], jac=gradient,
                          method='SLSQP', bounds=[(0, 1)]*n+[(0, 2)]*n,
                          constraints=constraints, options={'ftol': 1e-12, 'maxiter': 1000})
        if result.success and (matrix@result.x-rhs).min() >= -1e-9:
            solution = result; break
    if solution is None:
        raise RuntimeError('Stable convex solver failed: '+str(result.message))
    risky = solution.x[:n]*total
    cost = cost_rate * float(np.abs(risky-holdings[:-1]).sum())
    values = np.r_[risky, total-risky.sum()-cost]
    if values.min() < -.005 or values[-1] < floor-.005:
        raise AssertionError('Cash feasibility failed.')
    if (risky/values.sum() > cap+1e-7).any():
        raise AssertionError('Post-fee ETF cap failed.')
    if abs(values.sum()+cost-total) > 1e-5:
        raise AssertionError('Self-financing failed.')
    return values, cost, {'solver': 'scaled_SLSQP_same_convex_objective',
                         'requested_floor': float(cash_floor), 'feasible_floor': floor}
