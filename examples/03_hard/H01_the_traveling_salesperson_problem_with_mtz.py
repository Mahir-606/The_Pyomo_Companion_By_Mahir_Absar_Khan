"""
The Pyomo Companion, Example H01 (Hard)
The Traveling Salesperson Problem with MTZ Subtour Elimination

Find the shortest round trip through 10 cities and prove it by enumeration.

PROBLEM

A field technician must visit 10 sites (site 0 is the office) exactly once and return to the office, travelling the shortest total distance. Site coordinates are random (seeded). Formulate the TSP with the Miller–Tucker–Zemlin (MTZ) constraints, then verify the answer by checking all 9! = 362,880 tours.

MODEL

    x[i,j] ∈ {0,1} for i ≠ j (travel i → j),   u[i] ∈ [1, n−1] for i ≥ 1 (visit order)
    
    minimize   Σ dist[i,j]·x[i,j]
    s.t.       Σ_j x[i,j] = 1   ∀ i         (leave every city once)
               Σ_i x[i,j] = 1   ∀ j         (enter every city once)
               u[i] − u[j] + (n−1)·x[i,j] ≤ n − 2     ∀ i ≠ j, i,j ≥ 1      (MTZ: no subtours)

Concepts: sparse arc Set, MTZ constraints, extracting a tour from binaries, brute-force verification
Solvers:  highs

Author: Mahir Absar Khan
"""
# For brute-force verification.
import itertools, math
# Coordinates and distances.
import numpy as np
# Tour plot.
import matplotlib.pyplot as plt
# Import Pyomo.
import pyomo.environ as pyo

# Number of cities (0 = office).
n = 10
# Random coordinates.
xy = np.random.default_rng(11).uniform(0, 100, (n, 2))
# Euclidean distance for every ordered pair.
dist = {(i, j): float(np.hypot(*(xy[i] - xy[j]))) for i in range(n) for j in range(n) if i != j}

# New model.
m = pyo.ConcreteModel()
# Cities.
m.N = pyo.RangeSet(0, n - 1)
# Arcs: all ordered pairs with i ≠ j (no self-loops).
m.A = pyo.Set(initialize=dist.keys(), dimen=2)
# Travel decision per arc.
m.x = pyo.Var(m.A, within=pyo.Binary)
# MTZ order variables (u[0] is unused but harmless).
m.u = pyo.Var(m.N, bounds=(1, n - 1))

# Total travelled distance.
m.length = pyo.Objective(expr=sum(dist[a] * m.x[a] for a in m.A))
# Out-degree 1.
m.leave = pyo.Constraint(m.N, rule=lambda m, i: sum(m.x[i, j] for j in m.N if j != i) == 1)
# In-degree 1.
m.enter = pyo.Constraint(m.N, rule=lambda m, j: sum(m.x[i, j] for i in m.N if i != j) == 1)

# MTZ for every arc not touching the office.
@m.Constraint(m.A)
def mtz(m, i, j):
    if i == 0 or j == 0:
        # The office is the tour's start, so it is excluded.
        return pyo.Constraint.Skip
    # If i→j is used then u[j] ≥ u[i] + 1: positions strictly increase, so no cycle can avoid
    # city 0.
    return m.u[i] - m.u[j] + (n - 1) * m.x[i, j] <= n - 2

# Solve.
res = pyo.SolverFactory("highs").solve(m)

# Successor of each city from the binary solution.
succ = {i: j for (i, j) in m.A if pyo.value(m.x[i, j]) > 0.5}
# Walk the successor map from the office...
tour, city = [0], succ[0]
while city != 0:
    # ...until we return.
    tour.append(city); city = succ[city]
print("Tour:", " → ".join(map(str, tour + [0])))
print(f"MILP length: {pyo.value(m.length):.2f}")

# Brute force: try every order of cities 1..9 (362,880 tours).
best = min(itertools.permutations(range(1, n)),
           key=lambda p: sum(dist[a, b] for a, b in zip((0,) + p, p + (0,))))
best_len = sum(dist[a, b] for a, b in zip((0,) + best, best + (0,)))
print(f"Brute force: {best_len:.2f}  (match: {math.isclose(best_len, pyo.value(m.length), rel_tol=1e-6)})")

# Draw the tour.
fig, ax = plt.subplots(figsize=(5, 5))
pts = xy[tour + [0]]
ax.plot(pts[:, 0], pts[:, 1], "-", color="#ff2e7e", lw=2)
ax.scatter(*xy.T, color="#06222e", zorder=3)
for i in range(n):
    ax.annotate(str(i), xy[i], xytext=(4, 4), textcoords="offset points", fontsize=9)
ax.set_title("Optimal tour (MTZ formulation)"); fig.tight_layout(); fig.savefig("h01_tour.png", dpi=110)
