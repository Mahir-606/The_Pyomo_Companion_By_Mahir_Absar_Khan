"""
The Pyomo Companion, Example M04 (Medium)
Lot Sizing with Setup Costs: The Big-M Switch

When to switch the machine on: trade setup costs against inventory holding costs.

PROBLEM

A machine produces one product over 8 weeks. Each week it runs, it incurs a setup cost of $500 regardless of quantity. Holding inventory costs $2 per unit per week. Capacity is 300 units/week. Demand must be met each week, starting with zero stock. When should the machine run, and how much should it make?

| Week | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Demand | 80 | 120 | 60 | 150 | 90 | 40 | 170 | 110 |

MODEL

    P[t] ≥ 0, I[t] ≥ 0, y[t] ∈ {0,1}
    
    minimize   Σ_t ( 500·y[t] + 2·I[t] )
    s.t.       I[t] = I[t−1] + P[t] − d[t]          (I[0] = 0)
               P[t] ≤ M[t]·y[t],   M[t] = min(capacity, demand from t to the end)

Concepts: big-M constraints, choosing a tight M, binary setup variables, Expression, summary table
Solvers:  highs

Author: Mahir Absar Khan
"""
# Import Pyomo.
import pyomo.environ as pyo

# Weekly demand.
demand = [80, 120, 60, 150, 90, 40, 170, 110]
# Setup cost, holding cost, capacity.
SETUP, HOLD, CAP = 500, 2, 300
T = len(demand)

# New model.
m = pyo.ConcreteModel()
# Weeks 1..8.
m.T = pyo.RangeSet(1, T)
# Shift Python's 0-based list to 1-based weeks.
m.d = pyo.Param(m.T, initialize={t: demand[t - 1] for t in range(1, T + 1)})
# Production.
m.P = pyo.Var(m.T, within=pyo.NonNegativeReals)
# End-of-week inventory.
m.I = pyo.Var(m.T, within=pyo.NonNegativeReals)
# 1 if the machine is set up (runs) in week t.
m.y = pyo.Var(m.T, within=pyo.Binary)

# A *tight* big-M: never produce more than capacity or than all remaining demand.
def big_m(t):
    # Smaller M → tighter LP relaxation → faster solves and fewer numerical issues.
    return min(CAP, sum(demand[t - 1:]))

# Setup plus holding cost.
m.cost = pyo.Objective(expr=sum(SETUP * m.y[t] + HOLD * m.I[t] for t in m.T))
# Inventory balance. Integer RangeSets allow `t - 1` directly.
m.balance = pyo.Constraint(m.T, rule=lambda m, t: m.I[t] == (m.I[t - 1] if t > 1 else 0) + m.P[t] - m.d[t])
# Big-M switch: if y = 0 then P ≤ 0; if y = 1 then P ≤ M (no real limit).
m.setup = pyo.Constraint(m.T, rule=lambda m, t: m.P[t] <= big_m(t) * m.y[t])

# Solve.
pyo.SolverFactory("highs").solve(m)

# Optimal cost.
print(f"Total cost: ${pyo.value(m.cost):,.0f}")
# Plan table.
print("Week  Setup  Produce  Demand  Inventory")
for t in m.T:
    # `int(round(...))` hides solver noise such as -0.0000001.
    print(f"{t:4d} {int(round(pyo.value(m.y[t]))):6d} {int(round(pyo.value(m.P[t]))):8d} {m.d[t]:7d} {int(round(pyo.value(m.I[t]))):10d}")
runs = sum(round(pyo.value(m.y[t])) for t in m.T)
print(f"Machine runs {runs} of {T} weeks.")
