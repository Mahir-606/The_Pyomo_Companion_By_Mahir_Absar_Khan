"""
The Pyomo Companion, Example M03 (Medium)
Nurse Rostering: A Healthcare Scheduling MILP

Build a fair weekly roster that covers every shift, respects rest rules and honours
days-off requests where possible.

PROBLEM

A hospital ward has 8 nurses and runs three shifts per day (Day, Evening, Night) for 7 days. Required nurses per shift: Day 2, Evening 2, Night 1. Rules:

1. A nurse works at most one shift per day.
2. A nurse works at most 5 shifts per week and at least 3.
3. No Night shift followed by a Day shift the next morning (rest rule).
4. Nurses have submitted days-off requests. Honour them if possible; each violation costs 10 penalty points.

Minimize penalty points, with a small tie-breaker that discourages nights (1 point each).

MODEL

    x[n,d,s] ∈ {0,1}   (nurse n works shift s on day d)
    
    minimize   10·Σ_(n,d)∈Requests Σ_s x[n,d,s]  +  Σ_n Σ_d x[n,d,Night]
    s.t.       Σ_n x[n,d,s] = need[s]                      ∀ d,s
               Σ_s x[n,d,s] ≤ 1                             ∀ n,d
               3 ≤ Σ_d Σ_s x[n,d,s] ≤ 5                     ∀ n
               x[n,d,Night] + x[n,d+1,Day] ≤ 1              ∀ n, d < 7

Concepts: three-index binary variables, rest-rule constraints, soft constraints with penalties, pandas roster table
Solvers:  highs

Author: Mahir Absar Khan
"""
# pandas to print the roster as a table.
import pandas as pd
# Import Pyomo.
import pyomo.environ as pyo

# Nurse names.
nurses = ["Ana", "Ben", "Cara", "Dev", "Eli", "Fay", "Gus", "Hana"]
# Days of the week.
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# Day, Evening, Night.
shifts = ["D", "E", "N"]
# Required staff per shift.
need = {"D": 2, "E": 2, "N": 1}
# Days-off requests as a set of (nurse, day) pairs.
requests = {("Ana", "Sat"), ("Ana", "Sun"), ("Ben", "Mon"), ("Cara", "Wed"),
            ("Dev", "Fri"), ("Eli", "Sat"), ("Fay", "Sun"), ("Gus", "Tue"), ("Hana", "Fri")}

# New model.
m = pyo.ConcreteModel()
# Nurses.
m.N = pyo.Set(initialize=nurses)
# Days, ordered so we can use next().
m.D = pyo.Set(initialize=days, ordered=True)
# Shifts.
m.S = pyo.Set(initialize=shifts)
# 8 × 7 × 3 = 168 binary variables.
m.x = pyo.Var(m.N, m.D, m.S, within=pyo.Binary)

# Soft constraints live in the objective.
m.penalty = pyo.Objective(expr=
    # 10 points for every shift worked on a requested day off.
    10 * sum(m.x[n, d, s] for (n, d) in requests for s in m.S)
    # 1 point per night shift (tie-breaker: spread nights thinly).
    + sum(m.x[n, d, "N"] for n in m.N for d in m.D))

# Hard: coverage of every shift on every day.
@m.Constraint(m.D, m.S)
def coverage(m, d, s):
    return sum(m.x[n, d, s] for n in m.N) == need[s]

# Hard: one shift per nurse per day.
@m.Constraint(m.N, m.D)
def one_shift(m, n, d):
    return sum(m.x[n, d, s] for s in m.S) <= 1

# Hard: weekly workload between 3 and 5 shifts.
@m.Constraint(m.N)
def workload(m, n):
    # `pyo.inequality(lo, expr, hi)` writes a ranged constraint lo ≤ expr ≤ hi.
    return pyo.inequality(3, sum(m.x[n, d, s] for d in m.D for s in m.S), 5)

# Hard: rest rule.
@m.Constraint(m.N, m.D)
def rest(m, n, d):
    # Sunday has no "next day" inside this week...
    if d == m.D.last():
        # ...so Constraint.Skip tells Pyomo not to create this index.
        return pyo.Constraint.Skip
    # Night today and Day tomorrow cannot both be 1.
    return m.x[n, d, "N"] + m.x[n, m.D.next(d), "D"] <= 1

# Solve.
pyo.SolverFactory("highs").solve(m)

# Empty table: nurses × days.
roster = pd.DataFrame("", index=nurses, columns=days)
for n in m.N:
    for d in m.D:
        for s in m.S:
            if pyo.value(m.x[n, d, s]) > 0.5:
                # Write the shift letter into the cell.
                roster.loc[n, d] = s
# Count shifts per nurse.
roster["Total"] = (roster[days] != "").sum(axis=1)
# Show "·" for days off.
print(roster.replace("", "·").to_string())
# Which requests could not be honoured?
broken = [(n, d) for (n, d) in requests if roster.loc[n, d] != ""]
print("Penalty:", pyo.value(m.penalty), "| requests broken:", broken or "none")
