"""
The Pyomo Companion, Example M08 (Medium)
Single-Machine Scheduling with Disjunctive Big-M Constraints

Sequence jobs on one machine with release dates to minimize weighted completion time.

PROBLEM

Six jobs must be processed on one machine, one at a time, without interruption. Each job has a processing time *p*, a release time *r* (it cannot start earlier) and an importance weight *w*. Minimize the weighted sum of completion times Σ wⱼCⱼ.

| Job | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| p (h) | 4 | 2 | 6 | 3 | 5 | 1 |
| r (h) | 0 | 1 | 2 | 0 | 6 | 8 |
| w | 2 | 5 | 1 | 3 | 4 | 6 |

MODEL

    S[j] ≥ r[j] (start time),   y[i,j] ∈ {0,1} (1 if i is before j), for i < j
    
    minimize   Σ_j w[j]·(S[j] + p[j])
    s.t.       S[i] + p[i] ≤ S[j] + M·(1 − y[i,j])       (if i before j)
               S[j] + p[j] ≤ S[i] + M·y[i,j]             (if j before i)

Concepts: start-time variables, ordering binaries, either-or constraints, weighted completion time
Solvers:  highs

Author: Mahir Absar Khan
"""
# To enumerate job pairs.
import itertools
# Import Pyomo.
import pyomo.environ as pyo

# Processing times.
p = {"A": 4, "B": 2, "C": 6, "D": 3, "E": 5, "F": 1}
# Release times.
r = {"A": 0, "B": 1, "C": 2, "D": 0, "E": 6, "F": 8}
# Weights.
w = {"A": 2, "B": 5, "C": 1, "D": 3, "E": 4, "F": 6}
# A safe big-M: no job can finish after (latest release + total work).
M = max(r.values()) + sum(p.values())

# New model.
m = pyo.ConcreteModel()
# Jobs.
m.J = pyo.Set(initialize=p.keys())
# All unordered pairs (i, j) with i before j alphabetically: 15 pairs.
m.PAIRS = pyo.Set(initialize=list(itertools.combinations(p.keys(), 2)), dimen=2)
# Start time ≥ release time.
m.S = pyo.Var(m.J, bounds=lambda m, j: (r[j], M))
# Order decision for each pair.
m.y = pyo.Var(m.PAIRS, within=pyo.Binary)

# Completion time as a named Expression.
m.C = pyo.Expression(m.J, rule=lambda m, j: m.S[j] + p[j])
# Weighted completion time.
m.obj = pyo.Objective(expr=sum(w[j] * m.C[j] for j in m.J))

# First half of the disjunction for every pair.
@m.Constraint(m.PAIRS)
def i_before_j(m, i, j):
    # If y=1, i must finish before j starts; if y=0 the M makes it inactive.
    return m.C[i] <= m.S[j] + M * (1 - m.y[i, j])

# Second half.
@m.Constraint(m.PAIRS)
def j_before_i(m, i, j):
    # If y=0, j must finish before i starts.
    return m.C[j] <= m.S[i] + M * m.y[i, j]

# Solve.
pyo.SolverFactory("highs").solve(m)

# Sort jobs by start time to read the sequence.
order = sorted(m.J, key=lambda j: pyo.value(m.S[j]))
print("Sequence:", " → ".join(order))
print("Job  start  end  weight")
for j in order:
    print(f"  {j}  {pyo.value(m.S[j]):5.0f} {pyo.value(m.C[j]):4.0f} {w[j]:6d}")
# Round away floating-point noise (e.g. 192.999999).
print("Weighted completion time:", round(pyo.value(m.obj), 2))
