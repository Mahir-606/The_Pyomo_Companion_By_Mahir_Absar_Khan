"""
The Pyomo Companion, Example E08 (Easy)
Staff Shift Scheduling: Integer Variables and Wrap-Around Indexing

Cover a 24-hour demand profile with 8-hour shifts using the fewest staff.

PROBLEM

A hospital pharmacy divides the day into six 4-hour periods. Staff work 8-hour shifts (two consecutive periods) and may start at the beginning of any period. Shifts wrap around midnight, so a shift starting in period 6 continues into period 1. The minimum staff needed in each period:

| Period | 1 (00–04) | 2 (04–08) | 3 (08–12) | 4 (12–16) | 5 (16–20) | 6 (20–24) |
|---|---|---|---|---|---|---|
| Staff needed | 4 | 8 | 10 | 7 | 12 | 4 |

How many staff should start in each period to minimize the total head count?

MODEL

    x[t] ∈ ℤ₊  = number of staff starting at period t
    minimize     Σ_t x[t]
    subject to   x[t] + x[t−1] ≥ need[t]     ∀ t    (period 0 means period 6)

Concepts: RangeSet, NonNegativeIntegers, Param indexed by RangeSet, modular indexing
Solvers:  highs

Author: Mahir Absar Khan
"""
# Import Pyomo.
import pyomo.environ as pyo

# Staff required in each period.
need = {1: 4, 2: 8, 3: 10, 4: 7, 5: 12, 6: 4}

# New model.
m = pyo.ConcreteModel()
# RangeSet(1, 6) is the ordered integer set {1, 2, 3, 4, 5, 6}.
m.T = pyo.RangeSet(1, 6)
# Requirement per period.
m.need = pyo.Param(m.T, initialize=need)
# Staff starting at each period: whole numbers only.
m.x = pyo.Var(m.T, within=pyo.NonNegativeIntegers)

# Minimize total staff.
m.headcount = pyo.Objective(expr=sum(m.x[t] for t in m.T))

# A tiny helper giving the period before t, wrapping 1 → 6.
def previous(t):
    # Plain Python logic on *data* (not on variables) is fine inside rules.
    return 6 if t == 1 else t - 1

# One coverage constraint per period.
@m.Constraint(m.T)
def cover(m, t):
    # People on duty in t = those who started in t plus those who started in t−1.
    return m.x[t] + m.x[previous(t)] >= m.need[t]

# Solve the integer program.
pyo.SolverFactory("highs").solve(m)

# Minimum head count.
print("Total staff:", int(pyo.value(m.headcount)))
# Show starts and coverage per period.
for t in m.T:
    # `value()` also evaluates whole expressions, not just variables.
    on_duty = pyo.value(m.x[t] + m.x[previous(t)])
    print(f"  period {t}: start {int(pyo.value(m.x[t])):2d}, on duty {on_duty:4.0f}, need {need[t]}")
