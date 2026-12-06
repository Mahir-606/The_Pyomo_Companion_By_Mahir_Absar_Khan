"""
The Pyomo Companion, Example H02 (Hard)
Capacitated Vehicle Routing (CVRP) with Load-Based MTZ Constraints

Plan delivery routes for a fleet of capacity-limited vans from one depot.

PROBLEM

A pharmacy distributor delivers to 10 clinics from a central depot. Each van carries at most 20 boxes, and at most 4 vans are available. Clinic demands are between 2 and 9 boxes. Find routes (each starting and ending at the depot) that serve every clinic exactly once with the minimum total distance.

MODEL

    x[i,j] ∈ {0,1},   q[i] = load on the van after visiting i,   d[i] ≤ q[i] ≤ Q
    
    minimize   Σ dist[i,j]·x[i,j]
    s.t.       Σ_j x[i,j] = 1,  Σ_j x[j,i] = 1          ∀ clinics i
               Σ_j x[0,j] = Σ_j x[j,0] ≤ K              (vans leaving = returning ≤ fleet)
               q[j] ≥ q[i] + d[j] − Q·(1 − x[i,j])      ∀ i ≠ j, i,j clinics     (load grows along a route)

Concepts: depot handling, load variables, fleet-size constraint, route extraction
Solvers:  highs

Author: Mahir Absar Khan
"""
# Data.
import numpy as np
# Route map.
import matplotlib.pyplot as plt
# Import Pyomo.
import pyomo.environ as pyo

# Seeded RNG.
rng = np.random.default_rng(5)
# Number of clinics; node 0 is the depot.
nc = 10
# Depot at the centre, clinics random.
xy = np.vstack([[50, 50], rng.uniform(0, 100, (nc, 2))])
demand = {i: int(d) for i, d in enumerate(rng.integers(2, 10, nc), start=1)} #: Demand per clinic (keys 1..10).
# Van capacity and fleet size.
Q, K = 20, 4
# All nodes.
V = range(nc + 1)
# Distances.
dist = {(i, j): float(np.hypot(*(xy[i] - xy[j]))) for i in V for j in V if i != j}

# New model.
m = pyo.ConcreteModel()
# All nodes.
m.V = pyo.Set(initialize=V)
# Clinics only.
m.C = pyo.Set(initialize=demand.keys())
# Arcs.
m.A = pyo.Set(initialize=dist.keys(), dimen=2)
# Arc used by some van?
m.x = pyo.Var(m.A, within=pyo.Binary)
# Load after visiting i. Its bounds already encode d[i] ≤ q[i] ≤ Q.
m.q = pyo.Var(m.C, bounds=lambda m, i: (demand[i], Q))

# Total distance.
m.dist = pyo.Objective(expr=sum(dist[a] * m.x[a] for a in m.A))
# Leave each clinic once.
m.out_c = pyo.Constraint(m.C, rule=lambda m, i: sum(m.x[i, j] for j in m.V if j != i) == 1)
# Enter each clinic once.
m.in_c = pyo.Constraint(m.C, rule=lambda m, i: sum(m.x[j, i] for j in m.V if j != i) == 1)
# As many vans return as leave.
m.depot_balance = pyo.Constraint(expr=sum(m.x[0, j] for j in m.C) == sum(m.x[j, 0] for j in m.C))
# No more than K vans.
m.fleet = pyo.Constraint(expr=sum(m.x[0, j] for j in m.C) <= K)

# Load-propagation (MTZ-style) for every clinic pair.
@m.Constraint(m.C, m.C)
# Not `load`: that name is reserved by Pyomo blocks (it would clash with the `load()` method).
def load_flow(m, i, j):
    if i == j:
        return pyo.Constraint.Skip
    # If the van goes i→j, the load at j includes j's demand. Also prevents subtours.
    return m.q[j] >= m.q[i] + demand[j] - Q * (1 - m.x[i, j])

solver = pyo.SolverFactory("highs")
# Safety limit for a harder MILP.
solver.options["time_limit"] = 120
res = solver.solve(m)
print("Status:", res.solver.termination_condition, f"| distance = {pyo.value(m.dist):.1f}")

# Successor map for clinics.
succ = {i: j for (i, j) in m.A if pyo.value(m.x[i, j]) > 0.5 and i != 0}
# Rebuild each route from the depot's outgoing arcs.
routes = []
for j in m.C:
    # A van starts with depot → j.
    if pyo.value(m.x[0, j]) > 0.5:
        route = [0, j]
        while route[-1] != 0:
            # Follow successors until back at the depot.
            route.append(succ[route[-1]])
        routes.append(route)
for k, r in enumerate(routes, 1):
    load_k = sum(demand[i] for i in r if i != 0)
    print(f"  Van {k}: {' → '.join(map(str, r))}   load {load_k}/{Q}")

# Plot routes in different colours.
fig, ax = plt.subplots(figsize=(5, 5))
colors = ["#ff2e7e", "#06222e", "#2a9d8f", "#e9a23b"]
for k, r in enumerate(routes):
    ax.plot(*xy[r].T, "-", color=colors[k % 4], lw=2)
ax.scatter(*xy[1:].T, s=[demand[i] * 15 for i in m.C], color="#06222e", zorder=3)
ax.scatter(*xy[0], marker="s", s=150, color="#ff2e7e", zorder=4)
ax.set_title("CVRP routes (square = depot)"); fig.tight_layout(); fig.savefig("h02_routes.png", dpi=110)
