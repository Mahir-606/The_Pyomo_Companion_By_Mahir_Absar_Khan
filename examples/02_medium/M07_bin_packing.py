"""
The Pyomo Companion, Example M07 (Medium)
Bin Packing: Minimizing Containers with Symmetry Breaking

Pack items into the fewest identical bins. Shows why symmetry breaking matters.

PROBLEM

Fourteen boxes with the weights below must be loaded into identical trucks with a capacity of 100 kg each. Use as few trucks as possible.

Weights (kg): 42, 63, 25, 18, 77, 51, 34, 29, 46, 12, 58, 38, 21, 66

MODEL

    y[b] ∈ {0,1} (truck b used),   x[i,b] ∈ {0,1} (item i in truck b)
    
    minimize   Σ_b y[b]
    s.t.       Σ_b x[i,b] = 1                         ∀ i    (each item packed once)
               Σ_i w[i]·x[i,b] ≤ 100·y[b]             ∀ b    (capacity, only if used)
               y[b] ≥ y[b+1]                          ∀ b    (symmetry breaking: use trucks in order)

Concepts: assignment + capacity linking, symmetry-breaking constraints, solver options (time limit), tee
Solvers:  highs

Author: Mahir Absar Khan
"""
# For the lower bound.
import math
# Import Pyomo.
import pyomo.environ as pyo

# Item weights.
w = [42, 63, 25, 18, 77, 51, 34, 29, 46, 12, 58, 38, 21, 66]
# Truck capacity.
CAP = 100
n = len(w)
# No packing can use fewer than ⌈total weight / capacity⌉ trucks.
lower_bound = math.ceil(sum(w) / CAP)

# New model.
m = pyo.ConcreteModel()
# Items.
m.I = pyo.RangeSet(0, n - 1)
# Potential trucks (worst case: one item per truck).
m.B = pyo.RangeSet(0, n - 1)
# Truck used?
m.y = pyo.Var(m.B, within=pyo.Binary)
# Item i placed in truck b?
m.x = pyo.Var(m.I, m.B, within=pyo.Binary)

# Minimize trucks used.
m.trucks = pyo.Objective(expr=sum(m.y[b] for b in m.B))
# Every item goes into exactly one truck.
m.assign = pyo.Constraint(m.I, rule=lambda m, i: sum(m.x[i, b] for b in m.B) == 1)
# Capacity, active only in used trucks.
m.capacity = pyo.Constraint(m.B, rule=lambda m, b: sum(w[i] * m.x[i, b] for i in m.I) <= CAP * m.y[b])
# Symmetry breaking: truck b+1 may be used only if truck b is.
m.order = pyo.Constraint(m.B, rule=lambda m, b: m.y[b] >= m.y[b + 1] if b < n - 1 else pyo.Constraint.Skip)

# HiGHS.
solver = pyo.SolverFactory("highs")
# Solver options are passed through a dict. Option names depend on the solver.
solver.options["time_limit"] = 60
# `tee=True` would stream the solver log to the screen. Useful for long runs.
res = solver.solve(m, tee=False)

used = int(round(pyo.value(m.trucks)))
print(f"Status: {res.solver.termination_condition}; trucks used: {used} (lower bound {lower_bound})")
# List contents of each used truck.
for b in m.B:
    items = [w[i] for i in m.I if pyo.value(m.x[i, b]) > 0.5]
    if items:
        print(f"  truck {b}: {items}  → {sum(items)} kg")
