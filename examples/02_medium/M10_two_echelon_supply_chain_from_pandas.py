"""
The Pyomo Companion, Example M10 (Medium)
Two-Echelon Supply Chain from pandas DataFrames

A plants → distribution centres → customers network built entirely from tabular data.

PROBLEM

A company has 2 plants, 3 candidate distribution centres (DCs) and 5 customer regions. Plants have production capacity and unit production cost; DCs have a fixed opening cost and throughput capacity; every lane has a unit transport cost. Choose which DCs to open and the flows to minimize total cost while meeting demand. All data comes in pandas DataFrames, as it would from CSV/Excel files in a real project.

MODEL

    minimize   Σ_p prod[p]·Σ_d f[p,d] + Σ_(p,d) c1[p,d]·f[p,d] + Σ_(d,k) c2[d,k]·g[d,k] + Σ_d fixed[d]·open[d]
    s.t.       Σ_d f[p,d] ≤ cap[p]                  ∀ plants p
               Σ_p f[p,d] = Σ_k g[d,k]              ∀ DCs d       (flow in = flow out)
               Σ_k g[d,k] ≤ thru[d]·open[d]         ∀ DCs d
               Σ_d g[d,k] = demand[k]               ∀ customers k

Concepts: pandas → dict conversion, sparse Sets, flow conservation at DCs, results back to DataFrame
Solvers:  highs

Author: Mahir Absar Khan
"""
# pandas for tabular data.
import pandas as pd
# Import Pyomo.
import pyomo.environ as pyo

# Plant table (would normally be pd.read_csv(...)).
plants = pd.DataFrame({"plant": ["P1", "P2"], "cap": [900, 700], "prod_cost": [5.0, 4.5]})
# DC table.
dcs = pd.DataFrame({"dc": ["D1", "D2", "D3"], "fixed": [3000, 2500, 2800], "thru": [800, 600, 700]})
# Customer table.
cust = pd.DataFrame({"cust": ["K1", "K2", "K3", "K4", "K5"], "demand": [200, 300, 250, 180, 270]})
# Plant→DC lanes as rows (from, to, cost).
lane1 = pd.DataFrame([("P1", "D1", 2.0), ("P1", "D2", 3.5), ("P1", "D3", 4.0),
                      ("P2", "D1", 3.0), ("P2", "D2", 1.5), ("P2", "D3", 2.5)], columns=["plant", "dc", "cost"])
# DC→customer lanes. Sparse: not every pair exists.
lane2 = pd.DataFrame([("D1", "K1", 1.0), ("D1", "K2", 2.0), ("D1", "K3", 3.5),
                      ("D2", "K2", 1.5), ("D2", "K3", 1.0), ("D2", "K4", 2.5),
                      ("D3", "K3", 2.0), ("D3", "K4", 1.0), ("D3", "K5", 1.2), ("D1", "K5", 4.0)], columns=["dc", "cust", "cost"])

# New model.
m = pyo.ConcreteModel()
# A pandas Series can initialize a Set directly.
m.P = pyo.Set(initialize=plants["plant"])
m.D = pyo.Set(initialize=dcs["dc"])
m.K = pyo.Set(initialize=cust["cust"])
# Lanes as a 2-D set of (plant, dc) tuples.
m.L1 = pyo.Set(initialize=list(lane1[["plant", "dc"]].itertuples(index=False, name=None)), dimen=2)
# (dc, customer) lanes.
m.L2 = pyo.Set(initialize=list(lane2[["dc", "cust"]].itertuples(index=False, name=None)), dimen=2)

# The key pandas idiom: `set_index(key)[column].to_dict()` → {key: value}.
m.cap = pyo.Param(m.P, initialize=plants.set_index("plant")["cap"].to_dict())
m.pcost = pyo.Param(m.P, initialize=plants.set_index("plant")["prod_cost"].to_dict())
m.fixed = pyo.Param(m.D, initialize=dcs.set_index("dc")["fixed"].to_dict())
m.thru = pyo.Param(m.D, initialize=dcs.set_index("dc")["thru"].to_dict())
m.dem = pyo.Param(m.K, initialize=cust.set_index("cust")["demand"].to_dict())
# A MultiIndex gives tuple keys {(plant, dc): cost}. Exactly what a 2-D Param wants.
m.c1 = pyo.Param(m.L1, initialize=lane1.set_index(["plant", "dc"])["cost"].to_dict())
m.c2 = pyo.Param(m.L2, initialize=lane2.set_index(["dc", "cust"])["cost"].to_dict())

# Plant→DC flow, only on existing lanes.
m.f = pyo.Var(m.L1, within=pyo.NonNegativeReals)
# DC→customer flow.
m.g = pyo.Var(m.L2, within=pyo.NonNegativeReals)
# Open DC?
m.open = pyo.Var(m.D, within=pyo.Binary)

# Total cost.
m.cost = pyo.Objective(expr=
    # Production + inbound transport.
    sum((m.pcost[p] + m.c1[p, d]) * m.f[p, d] for (p, d) in m.L1)
    # Outbound transport.
    + sum(m.c2[d, k] * m.g[d, k] for (d, k) in m.L2)
    # DC fixed costs.
    + sum(m.fixed[d] * m.open[d] for d in m.D))
# Plant capacity.
m.plant_cap = pyo.Constraint(m.P, rule=lambda m, p: sum(m.f[p, d] for (pp, d) in m.L1 if pp == p) <= m.cap[p])
# Flow conservation at each DC.
m.conserve = pyo.Constraint(m.D, rule=lambda m, d:
    sum(m.f[p, dd] for (p, dd) in m.L1 if dd == d) == sum(m.g[dd, k] for (dd, k) in m.L2 if dd == d))
# Throughput only if open.
m.dc_cap = pyo.Constraint(m.D, rule=lambda m, d: sum(m.g[dd, k] for (dd, k) in m.L2 if dd == d) <= m.thru[d] * m.open[d])
# Meet demand.
m.demand = pyo.Constraint(m.K, rule=lambda m, k: sum(m.g[d, kk] for (d, kk) in m.L2 if kk == k) == m.dem[k])

# Solve.
pyo.SolverFactory("highs").solve(m)

print(f"Total cost: ${pyo.value(m.cost):,.0f}")
print("Open DCs:", [d for d in m.D if pyo.value(m.open[d]) > 0.5])
# Results back into a DataFrame...
flows = pd.DataFrame([(d, k, pyo.value(m.g[d, k])) for (d, k) in m.L2], columns=["dc", "cust", "units"])
# ...and pivot into a DC × customer matrix.
table = flows.pivot(index="dc", columns="cust", values="units").fillna(0)
# Missing lanes show as 0. Export with `table.to_csv("flows.csv")`.
print(table.round(0).astype(int).to_string())
