"""
The Pyomo Companion, Example H10 (Hard)
Benders Decomposition for Facility Location

Implement a research-grade decomposition algorithm: split a MILP into a master and an LP
subproblem and add cuts until optimal.

PROBLEM

Solve a capacitated facility-location problem (8 sites, 40 customers, random data) with Benders decomposition:

- The master problem chooses which sites to open (binaries y) plus an estimate θ of transport cost.
- The subproblem, for fixed ŷ, is an LP that routes demand at minimum cost. Its dual values give a cut θ ≥ Q(ŷ) + Σ_j gⱼ(yⱼ − ŷⱼ).

Iterate until lower and upper bounds meet, and check against solving the full MILP directly.

MODEL

    Master:     min  Σ_j f_j y_j + θ     s.t.  Benders cuts,  Σ_j cap_j y_j ≥ Σ_i d_i,  y ∈ {0,1}
    Sub(ŷ):     Q(ŷ) = min Σ c_ij x_ij + P·Σ u_i
                       s.t.  Σ_j x_ij + u_i = d_i           (u = unmet demand, keeps it feasible)
                             Σ_i x_ij ≤ cap_j·ŷ_j            (dual π_j)
                             x_ij ≤ d_i·ŷ_j                  (dual μ_ij)
    Cut slope:  g_j = ∂Q/∂y_j = π_j·cap_j + Σ_i μ_ij·d_i
    Bounds:     LB = master objective,   UB = min over iterations of Σ f_j ŷ_j + Q(ŷ)

Concepts: master/subproblem loop, ConstraintList cuts, duals from Suffix, mutable Params for fixed decisions, convergence bounds
Solvers:  highs

Author: Mahir Absar Khan
"""
# Timing.
import time
# Data.
import numpy as np
# Import Pyomo.
import pyomo.environ as pyo

# Random instance.
rng = np.random.default_rng(42)
# Customers, sites.
nI, nJ = 40, 8
# Demands.
d = rng.integers(10, 40, nI).astype(float)
# Capacities.
cap = rng.integers(150, 300, nJ).astype(float)
# Fixed costs.
f = rng.integers(1500, 3000, nJ).astype(float)
# Coordinates.
cxy, sxy = rng.uniform(0, 100, (nI, 2)), rng.uniform(0, 100, (nJ, 2))
# Unit transport cost = distance.
c = np.linalg.norm(cxy[:, None] - sxy[None], axis=2)
# Penalty for unmet demand (large).
P = 1000.0
I, J = range(nI), range(nJ)

# ---- Subproblem (built once, re-solved many times) ----
sub = pyo.ConcreteModel()
# Fixed master decision, updated each iteration.
sub.ybar = pyo.Param(J, mutable=True, initialize=1.0)
sub.x = pyo.Var(I, J, within=pyo.NonNegativeReals)
sub.u = pyo.Var(I, within=pyo.NonNegativeReals)
sub.obj = pyo.Objective(expr=sum(c[i, j] * sub.x[i, j] for i in I for j in J) + P * sum(sub.u[i] for i in I))
sub.dem = pyo.Constraint(I, rule=lambda s, i: sum(s.x[i, j] for j in J) + s.u[i] == d[i])
# RHS depends on ŷ.
sub.capc = pyo.Constraint(J, rule=lambda s, j: sum(s.x[i, j] for i in I) <= cap[j] * s.ybar[j])
# RHS depends on ŷ.
sub.link = pyo.Constraint(I, J, rule=lambda s, i, j: s.x[i, j] <= d[i] * s.ybar[j])
# Import duals = ∂(objective)/∂(right-hand side).
sub.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)

# ---- Master problem ----
mas = pyo.ConcreteModel()
mas.y = pyo.Var(J, within=pyo.Binary)
# Estimate of the subproblem cost.
mas.theta = pyo.Var(within=pyo.NonNegativeReals)
mas.obj = pyo.Objective(expr=sum(f[j] * mas.y[j] for j in J) + mas.theta)
# Valid inequality: open enough capacity.
mas.enough = pyo.Constraint(expr=sum(cap[j] * mas.y[j] for j in J) >= d.sum())
# Benders cuts are appended here, one per iteration.
mas.cuts = pyo.ConstraintList()

solver = pyo.SolverFactory("highs")
LB, UB, t0 = -np.inf, np.inf, time.time()
print(" it        LB          UB      gap")
# At most 50 iterations.
for it in range(1, 51):
    # 1) Solve master → lower bound and trial ŷ.
    solver.solve(mas)
    LB = pyo.value(mas.obj)
    yhat = {j: round(pyo.value(mas.y[j])) for j in J}
    for j in J:
        # 2) Pass ŷ to the subproblem.
        sub.ybar[j] = yhat[j]
    # 3) Solve the LP subproblem.
    solver.solve(sub)
    Q = pyo.value(sub.obj)
    # Any ŷ gives a feasible solution → upper bound.
    UB = min(UB, sum(f[j] * yhat[j] for j in J) + Q)
    gap = (UB - LB) / UB
    print(f"{it:3d} {LB:11.1f} {UB:11.1f} {gap:8.4%}")
    # Converged: bounds meet.
    if gap < 1e-6:
        break
    # Cut slope from the duals (chain rule on RHS = cap·y and d·y).
    g = {j: sub.dual[sub.capc[j]] * cap[j] + sum(sub.dual[sub.link[i, j]] * d[i] for i in I) for j in J}
    # 4) Add the optimality cut and repeat.
    mas.cuts.add(mas.theta >= Q + sum(g[j] * (mas.y[j] - yhat[j]) for j in J))
t_benders = time.time() - t0

# ---- Check: monolithic MILP ----
full = pyo.ConcreteModel()
full.y = pyo.Var(J, within=pyo.Binary); full.x = pyo.Var(I, J, within=pyo.NonNegativeReals)
full.obj = pyo.Objective(expr=sum(f[j] * full.y[j] for j in J) + sum(c[i, j] * full.x[i, j] for i in I for j in J))
full.dem = pyo.Constraint(I, rule=lambda m, i: sum(m.x[i, j] for j in J) == d[i])
full.capc = pyo.Constraint(J, rule=lambda m, j: sum(m.x[i, j] for i in I) <= cap[j] * m.y[j])
full.link = pyo.Constraint(I, J, rule=lambda m, i, j: m.x[i, j] <= d[i] * m.y[j])
solver.solve(full)
print(f"Benders: {UB:.1f} in {it} iterations ({t_benders:.1f}s); open sites {[j for j in J if yhat[j]]}")
print(f"Full MILP: {pyo.value(full.obj):.1f}; open sites {[j for j in J if pyo.value(full.y[j]) > 0.5]}")
