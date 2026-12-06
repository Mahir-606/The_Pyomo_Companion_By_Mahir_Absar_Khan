"""
The Pyomo Companion, Example E05 (Easy)
The 0-1 Knapsack: Choosing a Subset

Pick research equipment that fits a budget and maximizes value.

PROBLEM

A lab has a budget of $10,000 and is considering eight purchases. Each has a cost and a "value score" from the team. Which items should it buy to maximize total value within budget?

| Item | GPU | Sensor | Laptop | Printer | Drone | Microscope | Server | Camera |
|---|---|---|---|---|---|---|---|---|
| Cost ($) | 3,000 | 1,200 | 1,800 | 600 | 2,500 | 4,000 | 3,500 | 900 |
| Value | 9 | 4 | 5 | 2 | 6 | 8 | 7 | 3 |

MODEL

    maximize     Σ_i value[i]·pick[i]
    subject to   Σ_i cost[i]·pick[i] ≤ 10000
                 pick[i] ∈ {0,1}

Concepts: Binary, Param with dict, objective with sum, list comprehension on results
Solvers:  highs

Author: Mahir Absar Khan
"""
# Import Pyomo.
import pyomo.environ as pyo

# Cost of each candidate item.
cost = {"GPU": 3000, "Sensor": 1200, "Laptop": 1800, "Printer": 600,
        "Drone": 2500, "Microscope": 4000, "Server": 3500, "Camera": 900}
# Value score of each item.
value = {"GPU": 9, "Sensor": 4, "Laptop": 5, "Printer": 2,
         "Drone": 6, "Microscope": 8, "Server": 7, "Camera": 3}
# Underscores in numbers are just for readability in Python.
budget = 10_000

# New model.
m = pyo.ConcreteModel()
# Set of items.
m.I = pyo.Set(initialize=cost.keys())
# pick[i] = 1 if we buy item i.
m.pick = pyo.Var(m.I, within=pyo.Binary)

# Maximize total value of chosen items.
m.value = pyo.Objective(expr=sum(value[i] * m.pick[i] for i in m.I), sense=pyo.maximize)
# Spend no more than the budget.
m.budget = pyo.Constraint(expr=sum(cost[i] * m.pick[i] for i in m.I) <= budget)

# Solve the integer program.
pyo.SolverFactory("highs").solve(m)

# A list comprehension collects items whose variable is 1 (> 0.5 is a safe test).
chosen = [i for i in m.I if pyo.value(m.pick[i]) > 0.5]
# Total money spent on the chosen items.
spent = sum(cost[i] for i in chosen)
# Print the shopping list.
print("Buy:", ", ".join(chosen))
# `:,` adds thousands separators.
print(f"Total value = {pyo.value(m.value):.0f},  spent = ${spent:,} of ${budget:,}")
