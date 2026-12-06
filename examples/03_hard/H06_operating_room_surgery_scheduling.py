"""
The Pyomo Companion, Example H06 (Hard)
Operating-Room Surgery Scheduling: A Healthcare MILP

Assign elective surgeries to operating rooms over a week, minimizing overtime and
delays.

PROBLEM

A hospital has 2 operating rooms (ORs) over 3 days, each with 6 regular hours per day. Up to 2 overtime hours per OR-day are allowed at a cost of $1,000/hour. Twelve surgeries are waiting (duration includes cleaning). Urgent surgeries must be done by day 2; others may be deferred to next week at a penalty (urgent: not allowed; normal: $1,500; low: $500). Each surgeon can work in only one OR per day. Minimize overtime cost + deferral penalties + a small preference for earlier days.

MODEL

    x[s,r,d] ∈ {0,1} (surgery s in OR r on day d),  defer[s] ∈ {0,1},  ot[r,d] ∈ [0,2],  z[k,r,d] ∈ {0,1}
    
    minimize   1000·Σ ot + Σ_s pen[s]·defer[s] + 10·Σ d·x[s,r,d]
    s.t.       Σ_(r,d) x[s,r,d] + defer[s] = 1                          ∀ s
               Σ_s dur[s]·x[s,r,d] ≤ 6 + ot[r,d]                         ∀ r,d
               x[s,r,d] = 0 for d > 2 if s urgent;   defer[s] = 0 if urgent
               x[s,r,d] ≤ z[surgeon(s),r,d],   Σ_r z[k,r,d] ≤ 1           (one room per surgeon per day)

Concepts: assignment to room-days, overtime variables, priority deadlines, surgeon linking binaries, deferral penalties
Solvers:  highs

Author: Mahir Absar Khan
"""
# Surgery list as a table.
import pandas as pd
# Import Pyomo.
import pyomo.environ as pyo

# Waiting list: id, surgeon, duration (h), priority.
surg = pd.DataFrame({
    "id":       ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10", "S11", "S12"],
    "surgeon":  ["Rao", "Rao", "Kim", "Kim", "Kim", "Lee", "Lee", "Diaz", "Diaz", "Rao", "Lee", "Diaz"],
    "dur":      [3.5, 2.0, 4.0, 1.5, 3.0, 5.0, 2.5, 3.0, 2.0, 4.5, 3.5, 6.0],
    "priority": ["urgent", "normal", "urgent", "low", "normal", "urgent", "low", "normal", "low", "normal", "normal", "low"],
# Index by surgery id for easy lookups.
}).set_index("id")
# Deferral penalty (None = not allowed).
PEN = {"urgent": None, "normal": 1500, "low": 500}

# New model.
m = pyo.ConcreteModel()
# Surgeries.
m.S = pyo.Set(initialize=surg.index)
# Rooms.
m.R = pyo.Set(initialize=["OR1", "OR2"])
# Days.
m.D = pyo.RangeSet(1, 3)
# Surgeons.
m.K = pyo.Set(initialize=surg["surgeon"].unique())
# Assignment.
m.x = pyo.Var(m.S, m.R, m.D, within=pyo.Binary)
# Postponed to next week?
m.defer = pyo.Var(m.S, within=pyo.Binary)
# Overtime hours, at most 2.
m.ot = pyo.Var(m.R, m.D, bounds=(0, 2))
# Surgeon k works in room r on day d?
m.z = pyo.Var(m.K, m.R, m.D, within=pyo.Binary)

# Priority rules by fixing variables before solving.
for s in m.S:
    if surg.loc[s, "priority"] == "urgent":
        # Urgent cases cannot be deferred...
        m.defer[s].fix(0)
        for r in m.R:
            # ...and must be done on day 1 or 2.
            m.x[s, r, 3].fix(0)

# Weighted objective.
m.obj = pyo.Objective(expr=
    # Overtime cost.
    1000 * sum(m.ot[r, d] for r in m.R for d in m.D)
    # Deferral penalties.
    + sum(PEN[surg.loc[s, "priority"]] * m.defer[s] for s in m.S if PEN[surg.loc[s, "priority"]])
    # Mild preference for earlier days.
    + 10 * sum(d * m.x[s, r, d] for s in m.S for r in m.R for d in m.D))

# Scheduled once, or deferred.
m.once = pyo.Constraint(m.S, rule=lambda m, s: sum(m.x[s, r, d] for r in m.R for d in m.D) + m.defer[s] == 1)
# Room-day capacity with overtime.
m.time = pyo.Constraint(m.R, m.D, rule=lambda m, r, d:
    sum(surg.loc[s, "dur"] * m.x[s, r, d] for s in m.S) <= 6 + m.ot[r, d])
# Surgery in (r, d) means its surgeon is in (r, d).
m.link = pyo.Constraint(m.S, m.R, m.D, rule=lambda m, s, r, d: m.x[s, r, d] <= m.z[surg.loc[s, "surgeon"], r, d])
# A surgeon cannot be in two rooms on the same day.
m.one_room = pyo.Constraint(m.K, m.D, rule=lambda m, k, d: sum(m.z[k, r, d] for r in m.R) <= 1)

# Solve.
pyo.SolverFactory("highs").solve(m)

print(f"Objective: {pyo.value(m.obj):,.0f}")
# Print the schedule day by day.
for d in m.D:
    for r in m.R:
        cases = [s for s in m.S if pyo.value(m.x[s, r, d]) > 0.5]
        hrs = sum(surg.loc[s, "dur"] for s in cases)
        detail = ", ".join(f"{s}({surg.loc[s, 'surgeon']},{surg.loc[s, 'dur']}h)" for s in cases)
        print(f"  Day {d} {r}: {hrs:4.1f} h  OT {pyo.value(m.ot[r, d]):3.1f}  | {detail}")
print("Deferred:", [f"{s} ({surg.loc[s, 'priority']})" for s in m.S if pyo.value(m.defer[s]) > 0.5] or "none")
