import numpy as np


def risk_lots(beta, covariance, unit_notionals, risk, collateral):
    """Choose whole opposite-side lots subject to standalone dollar SD and collateral."""
    if beta <= 0:
        return 0, 0, "nonpositive_hedge"
    if not np.isfinite(covariance).all():
        return 0, 0, "missing_covariance"
    max_a = int(collateral / unit_notionals[0])
    a = np.arange(1, max_a + 1)
    b = -np.rint(beta * a).astype(int)
    variance = a**2 * covariance[0, 0] + 2 * a * b * covariance[0, 1] + b**2 * covariance[1, 1]
    gross = a * unit_notionals[0] + abs(b) * unit_notionals[1]
    feasible = (b < 0) & (variance > 0) & (variance <= risk**2) & (gross <= collateral)
    hits = np.flatnonzero(feasible)
    if not len(hits):
        return 0, 0, "no_feasible_two_leg_lot"
    i = hits[-1]
    return int(a[i]), int(b[i]), "sized"
