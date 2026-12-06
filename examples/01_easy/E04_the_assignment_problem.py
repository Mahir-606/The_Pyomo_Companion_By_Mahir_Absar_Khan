"""
The Pyomo Companion, Example E04 (Easy)
The Assignment Problem: Binary Variables

Assign four workers to four jobs, one each, to minimize total time.

PROBLEM

Four workers must be assigned to four jobs, one worker per job and one job per worker. The hours each worker needs for each job:

| | Weld | Paint | Assemble | Inspect |
|---|---|---|---|---|
| Asha | 9 | 2 | 7 | 8 |
| Bilal | 6 | 4 | 3 | 7 |
| Chen | 5 | 8 | 1 | 8 |
| Dina | 7 | 6 | 9 | 4 |

Minimize the total hours.

MODEL

    x[w,j] ∈ {0,1}   (1 if worker w does job j)
    
    minimize     Σ_w Σ_j hours[w,j]·x[w,j]
    subject to   Σ_j x[w,j] = 1     ∀ w     (each worker gets one job)
                 Σ_w x[w,j] = 1     ∀ j     (each job gets one worker)

Concepts: Binary, decorator constraints, reading binary solutions, round()
Solvers:  highs

Author: Mahir Absar Khan
"""
# Import Pyomo.
import pyomo.environ as pyo

# Row labels.
workers = ["Asha", "Bilal", "Chen", "Dina"]
# Column labels.
jobs = ["Weld", "Paint", "Assemble", "Inspect"]
# Hours as a nested list (rows = workers).
table = [[9, 2, 7, 8], [6, 4, 3, 7], [5, 8, 1, 8], [7, 6, 9, 4]]
# Turn the grid into a {(worker, job): hours} dictionary.
hours = {(w, j): table[a][b] for a, w in enumerate(workers) for b, j in enumerate(jobs)}

# New model.
m = pyo.ConcreteModel()
# Set of workers.
m.W = pyo.Set(initialize=workers)
# Set of jobs.
m.J = pyo.Set(initialize=jobs)
# Hours as a 2-D parameter.
m.hours = pyo.Param(m.W, m.J, initialize=hours)
# Binary variables can only be 0 or 1: perfect for yes/no decisions.
m.x = pyo.Var(m.W, m.J, within=pyo.Binary)

# Minimize total hours (minimize is the default sense).
m.total = pyo.Objective(expr=sum(m.hours[w, j] * m.x[w, j] for w in m.W for j in m.J))

# One constraint per worker...
@m.Constraint(m.W)
def one_job_each(m, w):
    # ...exactly one job (`==` makes an equality constraint).
    return sum(m.x[w, j] for j in m.J) == 1

# One constraint per job...
@m.Constraint(m.J)
def one_worker_each(m, j):
    # ...exactly one worker.
    return sum(m.x[w, j] for w in m.W) == 1

# HiGHS handles binary/integer variables with branch-and-bound.
pyo.SolverFactory("highs").solve(m)

# Optimal objective.
print("Total hours:", pyo.value(m.total))
# Report each worker's job.
for w in m.W:
    for j in m.J:
        # Use `round()`: a solver may return 0.9999999 for a 1.
        if round(pyo.value(m.x[w, j])) == 1:
            # Print the assignment and its hours.
            print(f"  {w:6s} -> {j:9s} ({m.hours[w, j]} h)")
