"""
The Pyomo Companion, Example E09 (Easy)
Production and Inventory over Time: Linking Periods

Plan four months of production with changing costs and inventory holding costs.

PROBLEM

A factory must meet monthly demand for a product over four months. It can produce up to 400 units per month; production cost changes each month; leftover units can be stored for $2 per unit per month. Starting inventory is 50 units. No backorders.

| Month | Jan | Feb | Mar | Apr |
|---|---|---|---|---|
| Demand | 300 | 350 | 450 | 500 |
| Cost per unit ($) | 10 | 11 | 13 | 14 |

MODEL

    minimize     Σ_t ( cost[t]·P[t] + 2·I[t] )
    subject to   I[t] = I[t−1] + P[t] − D[t]      ∀ t   (I[Jan−1] = 50)
                 0 ≤ P[t] ≤ 400,   I[t] ≥ 0

Concepts: ordered Set, first(), prev(), multi-period balance, Expression
Solvers:  highs

Author: Mahir Absar Khan
"""
# Import Pyomo.
import pyomo.environ as pyo

# Time periods, in order.
months = ["Jan", "Feb", "Mar", "Apr"]
# zip pairs months with values → {"Jan": 300, ...}.
demand = dict(zip(months, [300, 350, 450, 500]))
# Production cost per month.
unit_cost = dict(zip(months, [10, 11, 13, 14]))
# Holding cost, capacity and initial inventory.
HOLD, CAP, I0 = 2, 400, 50

# New model.
m = pyo.ConcreteModel()
# An ordered set remembers the sequence, so we can ask for first/previous.
m.T = pyo.Set(initialize=months, ordered=True)
# Production each month, capped at 400.
m.P = pyo.Var(m.T, bounds=(0, CAP))
# End-of-month inventory (≥ 0 means no backorders).
m.I = pyo.Var(m.T, within=pyo.NonNegativeReals)

# A named Expression: a reusable piece of algebra (not a variable).
m.month_cost = pyo.Expression(m.T, rule=lambda m, t: unit_cost[t] * m.P[t] + HOLD * m.I[t])
# The objective just sums the named expressions.
m.total = pyo.Objective(expr=sum(m.month_cost[t] for t in m.T))

# Inventory balance for every month.
@m.Constraint(m.T)
def balance(m, t):
    # `m.T.first()` returns "Jan". Branching on the *index* is allowed.
    if t == m.T.first():
        # Before January we have the given starting stock.
        prev_inv = I0
    else:
        # `m.T.prev(t)` returns the previous month, e.g. prev("Mar") = "Feb".
        prev_inv = m.I[m.T.prev(t)]
    # Stock now = stock before + produced − sold.
    return m.I[t] == prev_inv + m.P[t] - demand[t]

# Solve.
pyo.SolverFactory("highs").solve(m)

# Optimal cost.
print(f"Total cost: ${pyo.value(m.total):,.0f}")
# Table header.
print("Month  Produce  Inventory  Cost")
# One row per month.
for t in m.T:
    print(f"{t:5s} {pyo.value(m.P[t]):8.0f} {pyo.value(m.I[t]):10.0f} {pyo.value(m.month_cost[t]):8.0f}")
