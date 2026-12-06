"""
The Pyomo Companion, Example M01 (Medium)
Capacitated Facility Location: Fixed Costs and Linking Constraints

Decide which warehouses to open and how to serve customers. The textbook MILP of supply-
chain design.

PROBLEM

A distributor is considering five candidate warehouse sites to serve ten customers on a 100 × 100 km map. Opening site *j* costs a fixed amount and gives a capacity. Shipping costs $1.2 per unit per km. Which sites should open, and which customers should each site serve, to minimize fixed + transport cost? Every customer's demand must be met in full and capacities respected. (Coordinates and demands are randomly generated with a fixed seed so you get the same data.)

MODEL

    open[j] ∈ {0,1},  x[i,j] ≥ 0  (units from site j to customer i)
    
    minimize   Σ_j fixed[j]·open[j] + Σ_i Σ_j 1.2·dist[i,j]·x[i,j]
    s.t.       Σ_j x[i,j] = demand[i]                 ∀ i     (serve all demand)
               Σ_i x[i,j] ≤ cap[j]·open[j]            ∀ j     (capacity only if open)
               x[i,j] ≤ demand[i]·open[j]             ∀ i,j   (tightening: no flow from closed sites)

Concepts: Binary + continuous mix, linking (big-M style) constraints, numpy data, matplotlib plot
Solvers:  highs

Author: Mahir Absar Khan
"""
# NumPy for random data and distances.
import numpy as np
# Matplotlib to draw the solution map.
import matplotlib.pyplot as plt
# Import Pyomo.
import pyomo.environ as pyo

# Seeded random generator: same data every run (reproducibility!).
rng = np.random.default_rng(7)
# 10 customer coordinates.
cust_xy = rng.uniform(0, 100, size=(10, 2))
# 5 candidate site coordinates.
site_xy = np.array([[20, 20], [20, 80], [50, 50], [80, 20], [80, 80]])
# Customer demands between 20 and 59 units.
demand = rng.integers(20, 60, size=10)
# Fixed opening cost per site ($).
fixed = [900, 1100, 1400, 950, 1000]
# Capacity per site (units).
cap = [180, 160, 260, 170, 160]
# Broadcasting computes all 10×5 Euclidean distances at once.
dist = np.linalg.norm(cust_xy[:, None, :] - site_xy[None, :, :], axis=2)

# New model.
m = pyo.ConcreteModel()
# Customers 0..9 (match NumPy's 0-based rows).
m.I = pyo.RangeSet(0, 9)
# Sites 0..4.
m.J = pyo.RangeSet(0, 4)
# Open site j or not.
m.open = pyo.Var(m.J, within=pyo.Binary)
# Units shipped from site j to customer i.
m.x = pyo.Var(m.I, m.J, within=pyo.NonNegativeReals)

# Total cost = fixed part + transport part.
m.cost = pyo.Objective(expr=
    # Pay the fixed cost only for opened sites.
    sum(fixed[j] * m.open[j] for j in m.J)
    # Transport cost proportional to distance × units.
    + sum(1.2 * dist[i, j] * m.x[i, j] for i in m.I for j in m.J))

# Each customer receives exactly its demand. `int()` converts NumPy ints to Python ints.
m.serve = pyo.Constraint(m.I, rule=lambda m, i: sum(m.x[i, j] for j in m.J) == int(demand[i]))
# A closed site (open=0) has zero capacity: this links binary and continuous variables.
m.capacity = pyo.Constraint(m.J, rule=lambda m, j: sum(m.x[i, j] for i in m.I) <= cap[j] * m.open[j])
# Redundant for correctness but makes the LP relaxation tighter, so the solver finishes
# faster.
m.link = pyo.Constraint(m.I, m.J, rule=lambda m, i, j: m.x[i, j] <= int(demand[i]) * m.open[j])

# Solve the MILP.
res = pyo.SolverFactory("highs").solve(m)
# Status and objective.
print("Status:", res.solver.termination_condition, "| total cost:", round(pyo.value(m.cost), 1))
# Which sites opened.
opened = [j for j in m.J if pyo.value(m.open[j]) > 0.5]
# For each open site, list its customers and load.
for j in opened:
    served = [i for i in m.I if pyo.value(m.x[i, j]) > 1e-6]
    load = sum(pyo.value(m.x[i, j]) for i in m.I)
    print(f"  Site {j}: serves customers {served}, load {load:.0f}/{cap[j]}")

# Draw the network.
fig, ax = plt.subplots(figsize=(5.5, 5.5))
for i in m.I:
    for j in m.J:
        # Draw a line for every used customer–site link.
        if pyo.value(m.x[i, j]) > 1e-6:
            ax.plot(*zip(cust_xy[i], site_xy[j]), color="#9bb7c4", lw=1.5, zorder=1)
ax.scatter(*cust_xy.T, s=demand * 4, color="#06222e", label="customer (size = demand)", zorder=2)
ax.scatter(*site_xy[opened].T, marker="s", s=180, color="#ff2e7e", label="open site", zorder=3)
closed = [j for j in m.J if j not in opened]
ax.scatter(*site_xy[closed].T, marker="s", s=180, facecolors="none", edgecolors="#888", label="closed site", zorder=3)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.legend(loc="lower center", fontsize=8, ncol=3)
# Save the figure (the book shows it below).
ax.set_title("Optimal facility network"); fig.tight_layout(); fig.savefig("m01_map.png", dpi=110)
