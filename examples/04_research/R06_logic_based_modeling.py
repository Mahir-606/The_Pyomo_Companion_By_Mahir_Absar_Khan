"""
The Pyomo Companion, Example R06 (Research)
Logic-Based Modeling: Strip Packing with Pyomo.GDP (Optimization & Engineering 2022)

Pack rectangles into the shortest strip, comparing big-M and hull reformulations: the
paper's central "systematic reformulation" idea.

Based on:
  Chen, Q., Johnson, E. S., Bernal, D. E., Valentin, R., Kale, S., Bates, J., Siirola,
  J. D., & Grossmann, I. E. (2022). Pyomo.GDP: an ecosystem for logic based modeling and
  optimization development. Optimization and Engineering, 23, 607–642.
  https://link.springer.com/10.1007/s11081-021-09601-7
  This is a simplified re-implementation for teaching, using synthetic data.

PROBLEM

Pack six rectangles into a strip of width W = 10 so that the strip's length L is minimal. Rectangles cannot rotate or overlap. For every pair, one of four relations must hold: *i left of j*, *j left of i*, *i below j* or *j below i*. Formulate with GDP, then compare the big-M and hull reformulations: model size, LP relaxation bound, and time to optimality.

| Rectangle | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| width | 6 | 4 | 3 | 5 | 2 | 7 |
| length | 3 | 5 | 4 | 2 | 6 | 3 |

MODEL

    minimize  L
    s.t.      y_i + h_i ≤ L,   0 ≤ x_i ≤ W − w_i
              [x_i + w_i ≤ x_j] ∨ [x_j + w_j ≤ x_i] ∨ [y_i + h_i ≤ y_j] ∨ [y_j + h_j ≤ y_i]     ∀ i < j

Concepts: four-term disjunctions, gdp.bigm vs gdp.hull, LP relaxation strength, model statistics, cloning models
Solvers:  highs

Author: Mahir Absar Khan
"""
# Pairs and timing.
import itertools, time
# Packing picture.
import matplotlib.pyplot as plt
import matplotlib.patches as patches
# Pyomo core.
import pyomo.environ as pyo
# GDP.
from pyomo.gdp import Disjunction

# Rectangle sizes and strip width.
w = [6, 4, 3, 5, 2, 7]; h = [3, 5, 4, 2, 6, 3]; W = 10
# Upper bound on length: stack everything.
R = range(len(w)); Lmax = sum(h)

# Build the GDP model once.
m = pyo.ConcreteModel()
# Horizontal position (keeps the rectangle inside the strip).
m.x = pyo.Var(R, bounds=lambda m, i: (0, W - w[i]))
# Vertical position.
m.y = pyo.Var(R, bounds=lambda m, i: (0, Lmax - h[i]))
# Strip length to minimize.
m.L = pyo.Var(bounds=(max(h), Lmax))
m.obj = pyo.Objective(expr=m.L)
m.top = pyo.Constraint(R, rule=lambda m, i: m.y[i] + h[i] <= m.L)

# All 15 pairs.
m.P = pyo.Set(initialize=list(itertools.combinations(R, 2)), dimen=2)
# Shortcut syntax: a list of disjuncts, each a list of constraint expressions.
m.no_overlap = Disjunction(m.P, rule=lambda m, i, j: [
    # i left of j
    [m.x[i] + w[i] <= m.x[j]],
    # j left of i
    [m.x[j] + w[j] <= m.x[i]],
    # i below j
    [m.y[i] + h[i] <= m.y[j]],
    # j below i
    [m.y[j] + h[j] <= m.y[i]],
])

solver = pyo.SolverFactory("highs")
print(f"{'reformulation':14s} {'vars':>5s} {'cons':>5s} {'LP bound':>9s} {'MILP L':>7s} {'time s':>7s}")
# Same GDP, two reformulations.
for name in ["gdp.bigm", "gdp.hull"]:
    # clone() deep-copies the model so transformations don't interfere.
    mi = m.clone()
    # Reformulate disjunctions into algebraic constraints + binaries.
    pyo.TransformationFactory(name).apply_to(mi)
    # Count scalar variables...
    nv = sum(1 for _ in mi.component_data_objects(pyo.Var, active=True))
    # ...and constraints.
    nc = sum(1 for _ in mi.component_data_objects(pyo.Constraint, active=True))
    relax = mi.clone()
    # LP relaxation: binaries become [0, 1].
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(relax)
    solver.solve(relax); lp = pyo.value(relax.obj)
    t0 = time.time(); solver.solve(mi); dt = time.time() - t0
    print(f"{name:14s} {nv:5d} {nc:5d} {lp:9.2f} {pyo.value(mi.L):7.2f} {dt:7.2f}")
    sol = mi

# A simple bound: total area / width.
area_bound = sum(wi * hi for wi, hi in zip(w, h)) / W
print(f"Area lower bound: {area_bound:.2f}")
# Draw the optimal packing.
fig, ax = plt.subplots(figsize=(4, 4.5))
for i in R:
    ax.add_patch(patches.Rectangle((pyo.value(sol.x[i]), pyo.value(sol.y[i])), w[i], h[i],
                                   facecolor=["#06222e", "#ff2e7e", "#9bb7c4", "#2a9d8f", "#e9a23b", "#7a8b99"][i], edgecolor="white", lw=2))
    ax.text(pyo.value(sol.x[i]) + w[i] / 2, pyo.value(sol.y[i]) + h[i] / 2, str(i), color="white", ha="center", va="center")
ax.set_xlim(0, W); ax.set_ylim(0, pyo.value(sol.L)); ax.set_aspect("equal"); ax.set_title(f"L = {pyo.value(sol.L):.0f}")
fig.tight_layout(); fig.savefig("r06_packing.png", dpi=110)
