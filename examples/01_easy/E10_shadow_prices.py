"""
The Pyomo Companion, Example E10 (Easy)
Shadow Prices: What Is One More Hour Worth?

Read dual values to learn which resource is the bottleneck and how much it is worth.

PROBLEM

A bakery makes bread, cakes and cookies (profit per batch $8, $14, $10) using flour, sugar and oven time.

| Resource | Bread | Cake | Cookies | Available |
|---|---|---|---|---|
| Flour (kg) | 5 | 3 | 2 | 120 |
| Sugar (kg) | 0.5 | 3 | 2 | 60 |
| Oven (h) | 1 | 2 | 1.5 | 40 |

After finding the best plan, answer: which resource is worth buying more of, and how much would you pay for one more unit?

MODEL

    maximize     8b + 14c + 10k
    subject to   5b +   3c +   2k ≤ 120     (flour)     ← dual value = shadow price of flour
               0.5b +   3c +   2k ≤  60     (sugar)
                 1b +   2c + 1.5k ≤  40     (oven)
                 b, c, k ≥ 0

Concepts: Suffix, dual, rc (reduced cost), slack(), sensitivity analysis, mutable Param
Solvers:  highs

Author: Mahir Absar Khan
"""
# Import Pyomo.
import pyomo.environ as pyo

# Profit per batch.
profit = {"bread": 8, "cake": 14, "cookies": 10}
# Resource use per batch, nested dict resource → product → amount.
use = {"flour": {"bread": 5, "cake": 3, "cookies": 2},
       "sugar": {"bread": 0.5, "cake": 3, "cookies": 2},
       "oven":  {"bread": 1, "cake": 2, "cookies": 1.5}}
# Resource availability.
avail = {"flour": 120, "sugar": 60, "oven": 40}

# New model.
m = pyo.ConcreteModel()
# Products.
m.P = pyo.Set(initialize=profit.keys())
# Resources.
m.R = pyo.Set(initialize=avail.keys())
# mutable=True lets us change the value later without rebuilding the model.
m.avail = pyo.Param(m.R, initialize=avail, mutable=True)
# Batches of each product.
m.make = pyo.Var(m.P, within=pyo.NonNegativeReals)
# Total profit.
m.profit = pyo.Objective(expr=sum(profit[p] * m.make[p] for p in m.P), sense=pyo.maximize)
# One capacity constraint per resource.
m.res = pyo.Constraint(m.R, rule=lambda m, r: sum(use[r][p] * m.make[p] for p in m.P) <= m.avail[r])

# A Suffix named `dual` asks the solver to send back constraint dual values (shadow prices).
m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
# A Suffix named `rc` imports reduced costs of variables.
m.rc = pyo.Suffix(direction=pyo.Suffix.IMPORT)

# Keep the solver object so we can reuse it.
solver = pyo.SolverFactory("highs")
# First solve.
solver.solve(m)
# Optimal profit.
print(f"Profit = ${pyo.value(m.profit):.2f}")
# Production plan with reduced costs.
for p in m.P:
    # Read a suffix value with `m.rc[variable]`.
    print(f"  {p:8s} batches = {pyo.value(m.make[p]):6.2f}   reduced cost = {round(m.rc[m.make[p]], 6) + 0.0:6.2f}")
# For each resource, report dual and slack.
for r in m.R:
    # `m.dual[constraint]` = extra profit per extra unit; `uslack()` = upper bound minus body.
    print(f"  {r:6s} shadow price = {m.dual[m.res[r]]:5.2f}   unused = {m.res[r].uslack():6.2f}")

# Sensitivity test: one more oven hour (possible because the Param is mutable).
m.avail["oven"] = 41
# Re-solve the same model object.
solver.solve(m)
# The increase should equal the oven's shadow price.
print(f"With 41 oven hours, profit = ${pyo.value(m.profit):.2f}")
