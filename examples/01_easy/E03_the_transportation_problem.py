"""
The Pyomo Companion, Example E03 (Easy)
The Transportation Problem: Two-Dimensional Indexing

Ship goods from warehouses to stores at minimum cost. A classic network LP.

PROBLEM

Three warehouses (W1–W3) supply four stores (S1–S4). Supplies: W1 = 300, W2 = 400, W3 = 500 units. Demands: S1 = 250, S2 = 350, S3 = 400, S4 = 200. Shipping cost per unit:

| | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| W1 | 8 | 6 | 10 | 9 |
| W2 | 9 | 12 | 13 | 7 |
| W3 | 14 | 9 | 16 | 5 |

Find the cheapest shipping plan that meets every store's demand without exceeding any warehouse's supply.

MODEL

    minimize     Σ_i Σ_j c[i,j]·x[i,j]
    subject to   Σ_j x[i,j] ≤ supply[i]     ∀ i   (each warehouse)
                 Σ_i x[i,j] ≥ demand[j]     ∀ j   (each store)
                 x[i,j] ≥ 0

Concepts: Var over two sets, Constraint over a set, dictionary data, sum over one index
Solvers:  highs

Author: Mahir Absar Khan
"""
# Import Pyomo.
import pyomo.environ as pyo

# Units available at each warehouse.
supply = {"W1": 300, "W2": 400, "W3": 500}
# Units required at each store.
demand = {"S1": 250, "S2": 350, "S3": 400, "S4": 200}
# The cost table typed row by row, the way it appears on paper.
rows = {"W1": [8, 6, 10, 9], "W2": [9, 12, 13, 7], "W3": [14, 9, 16, 5]}
# Convert to a {(warehouse, store): cost} dict with a comprehension.
cost = {(w, s): rows[w][k] for w in supply for k, s in enumerate(demand)}

# New model.
m = pyo.ConcreteModel()
# Set of warehouses, taken from the dict keys.
m.W = pyo.Set(initialize=supply.keys())
# Set of stores.
m.S = pyo.Set(initialize=demand.keys())
# x[w, s] = units shipped from w to s. Indexed by two sets → 3×4 = 12 variables.
m.x = pyo.Var(m.W, m.S, within=pyo.NonNegativeReals)

# Total shipping cost.
m.cost = pyo.Objective(
    # Double loop inside `sum`: every (w, s) pair contributes cost × flow.
    expr=sum(cost[w, s] * m.x[w, s] for w in m.W for s in m.S),
    # We minimize.
    sense=pyo.minimize,
)

# Decorator style: `@m.Constraint(m.W)` creates an indexed constraint named after the function
# below.
@m.Constraint(m.W)
# The function name `supply_limit` becomes `m.supply_limit`.
def supply_limit(m, w):
    # Everything leaving warehouse w must not exceed its supply.
    return sum(m.x[w, s] for s in m.S) <= supply[w]

# Another decorated constraint, indexed by stores.
@m.Constraint(m.S)
# One constraint per store.
def meet_demand(m, s):
    # Everything arriving at store s must cover its demand.
    return sum(m.x[w, s] for w in m.W) >= demand[s]

# Solve.
res = pyo.SolverFactory("highs").solve(m)
# Confirm optimality.
print("Status:", res.solver.termination_condition)
# Optimal total cost.
print("Minimum cost:", pyo.value(m.cost))
# Header for the shipping plan.
print("Shipments (only non-zero):")
# Loop over every route...
for w in m.W:
    for s in m.S:
        # ...read the flow...
        q = pyo.value(m.x[w, s])
        # ...and print only routes that are used.
        if q > 1e-6:
            print(f"  {w} -> {s}: {q:6.0f} units  @ ${cost[w, s]}")
