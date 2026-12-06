"""
The Pyomo Companion, Example H05 (Hard)
Job-Shop Scheduling with Generalized Disjunctive Programming (GDP)

Schedule operations on machines with logical either-or constraints written directly as
disjunctions.

PROBLEM

Three jobs each consist of operations that must run in a given order on specific machines (times in hours):

| Job | Operation 1 | Operation 2 | Operation 3 |
|---|---|---|---|
| J1 | M1 (3) | M2 (2) | M3 (2) |
| J2 | M1 (2) | M3 (1) | M2 (4) |
| J3 | M2 (4) | M3 (3) | – |

A machine processes one operation at a time. Minimize the makespan (time when the last job finishes). Write the "one at a time" rule as logical disjunctions using Pyomo.GDP.

MODEL

    s[o] = start of operation o,   C_max = makespan
    
    minimize   C_max
    s.t.       s[o_next] ≥ s[o] + p[o]          (job precedence)
               C_max ≥ s[o] + p[o]               ∀ o
               [ s[a] + p[a] ≤ s[b] ]  ∨  [ s[b] + p[b] ≤ s[a] ]     ∀ pairs a,b on the same machine

Concepts: pyomo.gdp, Disjunct, Disjunction, TransformationFactory("gdp.bigm"), makespan, Gantt chart
Solvers:  highs

Author: Mahir Absar Khan
"""
# Pairs of operations.
import itertools
# Gantt chart.
import matplotlib.pyplot as plt
# Core Pyomo.
import pyomo.environ as pyo
# GDP components live in `pyomo.gdp`.
from pyomo.gdp import Disjunct, Disjunction

# Each job: ordered list of (machine, duration).
jobs = {"J1": [("M1", 3), ("M2", 2), ("M3", 2)],
        "J2": [("M1", 2), ("M3", 1), ("M2", 4)],
        "J3": [("M2", 4), ("M3", 3)]}
# Operation id (job, position) → (machine, duration).
ops = {(j, k): md for j, seq in jobs.items() for k, md in enumerate(seq)}
# Horizon: total work is a safe upper bound for any start time.
H = sum(d for _, d in ops.values())

# New model.
m = pyo.ConcreteModel()
# Operations.
m.O = pyo.Set(initialize=ops.keys(), dimen=2)
# Start times. Bounds matter: gdp.bigm derives its big-M values from them.
m.s = pyo.Var(m.O, bounds=(0, H))
# Makespan.
m.Cmax = pyo.Var(bounds=(0, H))
# Minimize it.
m.obj = pyo.Objective(expr=m.Cmax)

# A ConstraintList collects constraints added one by one with `.add()`.
m.prec = pyo.ConstraintList()
for j, seq in jobs.items():
    for k in range(len(seq) - 1):
        # Next operation of the job starts after the previous finishes.
        m.prec.add(m.s[j, k + 1] >= m.s[j, k] + seq[k][1])
    # Makespan ≥ completion of each job's last operation.
    m.prec.add(m.Cmax >= m.s[j, len(seq) - 1] + seq[-1][1])

# Pairs of operations sharing a machine.
pairs = [(a, b) for a, b in itertools.combinations(ops, 2) if ops[a][0] == ops[b][0]]
# Index for those pairs.
m.P = pyo.RangeSet(0, len(pairs) - 1)

# Two Disjuncts per pair: index 0 = "a before b", 1 = "b before a".
@m.Disjunct(m.P, [0, 1])
# Rule receives the Disjunct block `d` (a mini-model) and the indices.
def order(d, i, which):
    a, b = pairs[i]
    first, second = (a, b) if which == 0 else (b, a)
    # Constraint that holds only if this Disjunct is selected.
    d.c = pyo.Constraint(expr=m.s[first] + ops[first][1] <= m.s[second])

# Exactly one of the two Disjuncts must be true for each pair.
@m.Disjunction(m.P)
def no_overlap(m, i):
    # Return the list of alternative Disjuncts.
    return [m.order[i, 0], m.order[i, 1]]

# Reformulate the logic into a MILP with binaries and big-M constraints. Try "gdp.hull" too.
pyo.TransformationFactory("gdp.bigm").apply_to(m)
# Solve the transformed model.
pyo.SolverFactory("highs").solve(m)

print("Makespan:", round(pyo.value(m.Cmax), 2), "hours")
# Print operations in start-time order.
for (j, k) in sorted(m.O, key=lambda o: pyo.value(m.s[o])):
    mach, d = ops[j, k]
    print(f"  {j} op{k + 1} on {mach}: {pyo.value(m.s[j, k]):4.1f} → {pyo.value(m.s[j, k]) + d:4.1f}")
# Read which logical branch was chosen for each machine conflict.
for i in m.P:
    a, b = pairs[i]
    # Each Disjunct has a Boolean `indicator_var` (True = selected).
    a_first = pyo.value(m.order[i, 0].indicator_var)
    first, second = (a, b) if a_first else (b, a)
    print(f"  on {ops[a][0]}: {first[0]} op{first[1] + 1} before {second[0]} op{second[1] + 1}")

# Gantt chart: one row per machine.
fig, ax = plt.subplots(figsize=(7, 2.6))
colors = {"J1": "#06222e", "J2": "#ff2e7e", "J3": "#9bb7c4"}
for (j, k), (mach, d) in ops.items():
    ax.barh(mach, d, left=pyo.value(m.s[j, k]), color=colors[j], edgecolor="white")
    ax.text(pyo.value(m.s[j, k]) + d / 2, mach, j, ha="center", va="center", color="white", fontsize=8)
ax.invert_yaxis(); ax.set_xlabel("hours"); ax.set_title("Job-shop Gantt chart")
fig.tight_layout(); fig.savefig("h05_gantt.png", dpi=110)
