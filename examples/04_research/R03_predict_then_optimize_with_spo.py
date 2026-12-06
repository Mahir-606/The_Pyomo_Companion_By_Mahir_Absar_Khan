"""
The Pyomo Companion, Example R03 (Research)
Predict-then-Optimize with SPO+ (PyEPO, Math. Programming Computation 2024)

Learn arc costs from features and compare a standard regression with decision-focused
SPO+ training, using Pyomo as the solver oracle.

Based on:
  Tang, B., & Khalil, E. B. (2024). PyEPO: A PyTorch-based end-to-end predict-then-
  optimize library for linear and integer programming. Mathematical Programming
  Computation.
  https://arxiv.org/abs/2206.14234
  This is a simplified re-implementation for teaching, using synthetic data.

PROBLEM

On a 5×5 grid, travel from the top-left to the bottom-right corner moving only right or down (40 arcs). Arc costs depend nonlinearly (polynomial degree 6) on a 5-dimensional feature vector, plus multiplicative noise, following the PyEPO data recipe. With 400 training samples:

1. Two-stage: fit linear regression (minimize squared cost error), then optimize.
2. SPO+: fit the same linear model by subgradient descent on the SPO+ loss, solving an LP with Pyomo at every step.

Compare normalized regret on 200 test instances: the extra cost of the chosen path relative to the best path in hindsight.

MODEL

    Decision (LP, totally unimodular):   min_w  ĉᵀw   s.t.  flow conservation on the grid,  0 ≤ w ≤ 1
    
    Regret(ĉ, c) = cᵀw*(ĉ) − cᵀw*(c)                 normalized: Σ regret / Σ cᵀw*(c)
    SPO+ loss subgradient for ĉ = Bx:   g = 2·( w*(c) − w*(2ĉ − c) )·xᵀ

Concepts: shortest-path LP with mutable costs, two-stage vs end-to-end learning, SPO+ subgradient, normalized regret
Solvers:  highs

Author: Mahir Absar Khan
"""
# Data and linear algebra.
import numpy as np
# Two-stage baseline.
from sklearn.linear_model import LinearRegression
# Import Pyomo.
import pyomo.environ as pyo

# 5 × 5 nodes.
grid = 5
nodes = [(r, c) for r in range(grid) for c in range(grid)]
arcs = [((r, c), (r, c + 1)) for r, c in nodes if c < grid - 1] + \
       [((r, c), (r + 1, c)) for r, c in nodes if r < grid - 1]  # 20 "right" + 20 "down" arcs.
# Arcs, features, polynomial degree (6 = strongly nonlinear), noise half-width.
d, p, deg, noise = len(arcs), 5, 6, 0.2

# PyEPO-style data generation.
rng = np.random.default_rng(42)
# Hidden feature-to-cost map.
B_true = rng.binomial(1, 0.5, (d, p))
def gen(n):
    X = rng.normal(0, 1, (n, p))
    # Nonlinear costs: a linear model is misspecified.
    C = ((X @ B_true.T / np.sqrt(p) + 3) ** deg / 3.5**deg + 1) * rng.uniform(1 - noise, 1 + noise, (n, d))
    return X, C
# 400 training and 200 test instances.
Xtr, Ctr = gen(400); Xte, Cte = gen(200)

# ONE shortest-path model reused thousands of times.
m = pyo.ConcreteModel()
m.A = pyo.RangeSet(0, d - 1)
# Arc costs as mutable Params: changed before every solve.
m.c = pyo.Param(m.A, mutable=True, initialize=1.0)
# Flow on each arc. The LP solution is integral (TU matrix).
m.w = pyo.Var(m.A, bounds=(0, 1))
m.obj = pyo.Objective(expr=sum(m.c[a] * m.w[a] for a in m.A))
# Out-flow minus in-flow at node n.
def net_out(n):
    return sum(m.w[a] for a in m.A if arcs[a][0] == n) - sum(m.w[a] for a in m.A if arcs[a][1] == n)
# Source sends 1 unit, sink receives 1 unit.
m.flow = pyo.Constraint(nodes, rule=lambda m, r, c:
    net_out((r, c)) == (1 if (r, c) == (0, 0) else -1 if (r, c) == (grid - 1, grid - 1) else 0))
# APPSI interface: fast incremental re-solves when only Params change.
opt = pyo.SolverFactory("appsi_highs")

# The "optimization oracle" w*(c).
def solve(cost):
    for a in m.A:
        # Update costs (can be negative for 2ĉ − c, which is fine for an LP on a DAG).
        m.c[a] = float(cost[a])
    opt.solve(m)
    return np.array([pyo.value(m.w[a]) for a in m.A])

# Normalized regret of a predictor on a dataset.
def regret(model_fn, X, C):
    num = den = 0.0
    for x, c in zip(X, C):
        w_hat, w_opt = solve(model_fn(x)), solve(c)
        num += c @ w_hat - c @ w_opt; den += c @ w_opt
    return num / den

# 1) Two-stage: minimize squared error of cost predictions.
ls = LinearRegression().fit(Xtr, Ctr)
print(f"Two-stage linear regression : test regret {regret(lambda x: ls.predict(x[None])[0], Xte, Cte):6.2%}")

# 2) SPO+: precompute w*(c) for every training sample.
W_opt = np.array([solve(c) for c in Ctr])
# Warm start from the regression solution.
B, b0 = ls.coef_.copy(), ls.intercept_.copy()
# Running average of iterates (Polyak averaging smooths SGD noise).
B_avg, b_avg, n_avg = np.zeros_like(B), np.zeros_like(b0), 0
for epoch in range(5):
    # Small, decaying step size.
    lr = 0.005 / (1 + 0.5 * epoch)
    # Stochastic subgradient descent over shuffled samples.
    for i in np.random.default_rng(epoch).permutation(len(Xtr)):
        c_hat = B @ Xtr[i] + b0
        # SPO+ subgradient w.r.t. ĉ: one LP solve per step.
        g = 2 * (W_opt[i] - solve(2 * c_hat - Ctr[i]))
        # Chain rule through ĉ = Bx + b0.
        B -= lr * np.outer(g, Xtr[i]); b0 -= lr * g
        if epoch >= 1:
            # Accumulate iterates after a burn-in epoch.
            B_avg += B; b_avg += b0; n_avg += 1
B_avg, b_avg = B_avg / n_avg, b_avg / n_avg
print(f"SPO+ (same linear model)    : test regret {regret(lambda x: B_avg @ x + b_avg, Xte, Cte):6.2%}")
print(f"LP solves performed by the SPO+ loop: {5 * len(Xtr)}")
