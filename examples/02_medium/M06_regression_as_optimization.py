"""
The Pyomo Companion, Example M06 (Medium)
Regression as Optimization: Least Squares vs Least Absolute Deviations

Fit a line to noisy data with outliers two ways and see why the L1 fit is robust.

PROBLEM

You measured 30 (x, y) data points from a process that is roughly y = 2 + 0.5x, but four measurements are corrupted (large outliers). Fit the line *y = a + b·x* in two ways:

1. Least squares (L2): minimize Σ (yᵢ − a − b·xᵢ)². Classic regression.
2. Least absolute deviations (L1): minimize Σ |yᵢ − a − b·xᵢ|. More robust to outliers, and an LP.

Compare the fitted coefficients with the true ones.

MODEL

    L2:   minimize  Σ_i (y_i − a − b·x_i)²                                  (QP, Ipopt)
    
    L1:   minimize  Σ_i e_i
          s.t.      e_i ≥  y_i − a − b·x_i,   e_i ≥ −(y_i − a − b·x_i)        (LP, HiGHS)

Concepts: nonlinear (quadratic) objective, auxiliary variables for absolute values, comparing solvers, data analysis
Solvers:  highs, ipopt

Author: Mahir Absar Khan
"""
# Data generation.
import numpy as np
# Plot.
import matplotlib.pyplot as plt
# Import Pyomo.
import pyomo.environ as pyo

# Seeded RNG.
rng = np.random.default_rng(3)
# 30 x-values.
x = np.linspace(0, 20, 30)
# True line plus Gaussian noise.
y = 2 + 0.5 * x + rng.normal(0, 0.6, 30)
# Corrupt four points with large outliers.
y[[5, 12, 20, 27]] += np.array([9, -8, 10, 12])

# A small model factory: returns a model for "L2" or "L1".
def build(kind):
    m = pyo.ConcreteModel()
    # Data point indices.
    m.I = pyo.RangeSet(0, len(x) - 1)
    # Intercept: free variable (no bounds).
    m.a = pyo.Var(initialize=0.0)
    # Slope: free variable.
    m.b = pyo.Var(initialize=0.0)
    # Named residual expression rᵢ = yᵢ − a − b·xᵢ.
    m.resid = pyo.Expression(m.I, rule=lambda m, i: float(y[i]) - m.a - m.b * float(x[i]))
    if kind == "L2":
        # Sum of squared residuals.
        m.obj = pyo.Objective(expr=sum(m.resid[i] ** 2 for i in m.I))
    else:
        # Auxiliary eᵢ ≥ |rᵢ| (the standard absolute-value trick).
        m.e = pyo.Var(m.I, within=pyo.NonNegativeReals)
        # eᵢ ≥ rᵢ
        m.pos = pyo.Constraint(m.I, rule=lambda m, i: m.e[i] >= m.resid[i])
        # eᵢ ≥ −rᵢ. Minimizing Σeᵢ pushes eᵢ down to exactly |rᵢ|.
        m.neg = pyo.Constraint(m.I, rule=lambda m, i: m.e[i] >= -m.resid[i])
        m.obj = pyo.Objective(expr=sum(m.e[i] for i in m.I))
    return m

# Quadratic objective → nonlinear solver.
l2 = build("L2"); pyo.SolverFactory("ipopt").solve(l2)
# Linear program → LP solver.
l1 = build("L1"); pyo.SolverFactory("highs").solve(l1)

print("            intercept a   slope b")
print(f"truth            2.000     0.500")
for name, mod in [("least squares", l2), ("least abs dev", l1)]:
    print(f"{name:14s} {pyo.value(mod.a):8.3f}  {pyo.value(mod.b):8.3f}")
# Cross-check L2 with NumPy's closed-form regression.
ols = np.polyfit(x, y, 1)
print(f"numpy polyfit  {ols[1]:8.3f}  {ols[0]:8.3f}   (should match least squares)")

# Visual comparison.
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.scatter(x, y, color="#06222e", s=18, label="data (4 outliers)")
xx = np.array([0, 20])
ax.plot(xx, pyo.value(l2.a) + pyo.value(l2.b) * xx, color="#888", lw=2, label="least squares")
ax.plot(xx, pyo.value(l1.a) + pyo.value(l1.b) * xx, color="#ff2e7e", lw=2, label="least absolute deviations")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("m06_fit.png", dpi=110)
