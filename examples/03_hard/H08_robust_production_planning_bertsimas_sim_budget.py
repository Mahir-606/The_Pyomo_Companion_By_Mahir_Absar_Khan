"""
The Pyomo Companion, Example H08 (Hard)
Robust Production Planning (Bertsimas–Sim Budget of Uncertainty)

Protect a production plan against uncertain resource usage and measure the price of
robustness.

PROBLEM

A plant makes 4 products using 3 resources. The nominal resource use per unit is known, but each coefficient may deviate up to 15% above nominal. The planner wants a plan whose constraints stay feasible if up to Γ coefficients per constraint hit their worst case (Bertsimas & Sim, 2004). Solve for Γ = 0, 1, 2, 3, 4 and then estimate, by Monte Carlo simulation of random deviations, how often each plan actually violates a resource limit. That gives the price of robustness curve.

MODEL

    Nominal:   max Σ_j c_j x_j   s.t.  Σ_j a_ij x_j ≤ b_i,  x ≥ 0
    Robust (Γ_i protected deviations â_ij = 0.15·a_ij):
               Σ_j a_ij x_j + Γ·z_i + Σ_j p_ij ≤ b_i
               z_i + p_ij ≥ â_ij · x_j,    z_i, p_ij ≥ 0              (dual of the inner worst-case problem)

Concepts: robust counterpart via duality, auxiliary variables, mutable Γ, Monte Carlo evaluation
Solvers:  highs

Author: Mahir Absar Khan
"""
# Monte Carlo simulation.
import numpy as np
# Import Pyomo.
import pyomo.environ as pyo

# Profit per unit of each product.
c = [12, 15, 10, 18]
# Nominal resource use (rows = resources).
a = np.array([[2.0, 3.0, 1.5, 4.0],
              [1.0, 2.0, 2.5, 1.5],
              [3.0, 1.0, 2.0, 2.5]])
# Resource availability.
b = [100, 80, 110]
# Maximum relative deviation.
DEV = 0.15
I, J = range(3), range(4)

# New model.
m = pyo.ConcreteModel()
# Production quantities (indexed by a Python range).
m.x = pyo.Var(J, within=pyo.NonNegativeReals)
# Dual variable of the budget constraint, one per resource.
m.z = pyo.Var(I, within=pyo.NonNegativeReals)
# Dual variables of the per-coefficient bounds.
m.p = pyo.Var(I, J, within=pyo.NonNegativeReals)
# Budget of uncertainty Γ, changed in the loop.
m.Gamma = pyo.Param(mutable=True, initialize=0)
# Maximize profit.
m.profit = pyo.Objective(expr=sum(c[j] * m.x[j] for j in J), sense=pyo.maximize)

# Robust counterpart of each resource constraint.
m.robust = pyo.Constraint(I, rule=lambda m, i:
    sum(a[i, j] * m.x[j] for j in J) + m.Gamma * m.z[i] + sum(m.p[i, j] for j in J) <= b[i])
# Protection terms (from LP duality).
m.prot = pyo.Constraint(I, J, rule=lambda m, i, j: m.z[i] + m.p[i, j] >= DEV * a[i, j] * m.x[j])

# Seeded simulation.
rng = np.random.default_rng(0)
# Number of random scenarios.
N = 20000
# Each coefficient deviates with prob. 0.5, by a uniform amount up to 15%.
scen = a[None] * (1 + DEV * rng.uniform(0, 1, (N, 3, 4)) * (rng.uniform(0, 1, (N, 3, 4)) < 0.5))

solver = pyo.SolverFactory("highs")
print(" Γ   profit   plan (x1..x4)                violation rate")
# Sweep Γ.
for G in [0, 1, 2, 3, 4]:
    # Update the mutable Param.
    m.Gamma = G
    solver.solve(m)
    # Optimal plan as a NumPy vector.
    x = np.array([pyo.value(m.x[j]) for j in J])
    # Resource use in every scenario: shape (N, 3).
    usage = scen @ x
    # Fraction of scenarios where *any* resource is exceeded.
    viol = np.mean((usage > np.array(b) + 1e-9).any(axis=1))
    # `+ 0.0` turns -0.0 into 0.0 for clean printing.
    print(f" {G}   {pyo.value(m.profit):6.1f}   {np.round(x, 1) + 0.0!s:28s} {viol:6.1%}")
