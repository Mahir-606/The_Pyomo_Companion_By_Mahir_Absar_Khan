"""
The Pyomo Companion, Example M09 (Medium)
Piecewise-Linear Costs: Quantity Discounts with Piecewise

Buy from two suppliers whose unit price drops with volume, modeled with Pyomo's
Piecewise.

PROBLEM

A plant needs 1,500 tons of raw material. Two suppliers offer volume discounts, so their total cost is piecewise-linear (and concave: each extra ton gets cheaper):

| Supplier A: tons | 0 | 500 | 1,000 | 1,500 |
|---|---|---|---|---|
| total cost ($) | 0 | 50,000 | 90,000 | 120,000 |

| Supplier B: tons | 0 | 400 | 800 | 1,200 |
|---|---|---|---|---|
| total cost ($) | 0 | 44,000 | 80,000 | 108,000 |

How much should be bought from each supplier?

MODEL

    q[s] = tons bought from s,   cost[s] = f_s(q[s])  (piecewise-linear)
    
    minimize   cost[A] + cost[B]
    s.t.       q[A] + q[B] = 1500
               cost[s] = f_s(q[s])      modeled with binaries because f_s is concave

Concepts: Piecewise component, breakpoints, pw_constr_type, pw_repn (INC), nonconvex cost
Solvers:  highs

Author: Mahir Absar Khan
"""
# Import Pyomo.
import pyomo.environ as pyo

# Breakpoints (tons) for each supplier.
breaks = {"A": [0, 500, 1000, 1500], "B": [0, 400, 800, 1200]}
# Total cost at each breakpoint.
costs = {"A": [0, 50000, 90000, 120000], "B": [0, 44000, 80000, 108000]}
# Tons required.
NEED = 1500

# New model.
m = pyo.ConcreteModel()
# Suppliers.
m.S = pyo.Set(initialize=["A", "B"])
# Tons bought; the domain must lie inside the breakpoints.
m.q = pyo.Var(m.S, bounds=lambda m, s: (0, breaks[s][-1]))
# Cost from each supplier (defined by the Piecewise below).
m.cost = pyo.Var(m.S, within=pyo.NonNegativeReals)

# f_rule: given index s and a breakpoint value q, return the cost there.
def cost_curve(m, s, q):
    # Look up the matching cost for that breakpoint.
    return costs[s][breaks[s].index(q)]

# Piecewise links y = f(x) for an indexed pair of variables.
m.pw = pyo.Piecewise(
    # Index set: one curve per supplier.
    m.S,
    # Order is (y-variable, x-variable): cost = f(q).
    m.cost, m.q,
    # Breakpoints for each index (dict of lists).
    pw_pts=breaks,
    # Function giving f at each breakpoint.
    f_rule=cost_curve,
    # "EQ": cost == f(q). ("LB"/"UB" give ≥ / ≤, valid only for convex/concave cases.)
    pw_constr_type="EQ",
    # Representation. "INC" (incremental) adds binaries, needed for this concave cost.
    pw_repn="INC",
)

# Minimize total purchase cost.
m.total = pyo.Objective(expr=sum(m.cost[s] for s in m.S))
# Buy exactly what is needed.
m.need = pyo.Constraint(expr=sum(m.q[s] for s in m.S) == NEED)

# The INC representation is a MILP, so HiGHS works.
pyo.SolverFactory("highs").solve(m)
for s in m.S:
    q, c = pyo.value(m.q[s]), pyo.value(m.cost[s])
    print(f"Supplier {s}: {q:6.0f} t   cost ${c:9,.0f}   avg ${c / q if q else 0:6.1f}/t")
print(f"Total cost: ${pyo.value(m.total):,.0f}")
# Compare with a naive 50/50 split...
split = 750
# ...cost A(750) = 50k + 250·80 = 70k; B(750) = 80k − 50·90 = 75.5k (interpolated).
naive = (50000 + 250 * 80) + (80000 - 50 * 90)
print(f"Naive 50/50 split would cost ${naive:,.0f}")
