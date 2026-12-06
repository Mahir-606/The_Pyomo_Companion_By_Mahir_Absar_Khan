"""
The Pyomo Companion, Example E01 (Easy)
The Furniture Workshop: Your First Linear Program

Two products, two scarce resources, one profit to maximize. The smallest complete Pyomo
model.

PROBLEM

A small workshop makes tables and chairs. Each table earns a profit of $70 and each chair $50.

| Resource | Table needs | Chair needs | Available per week |
|---|---|---|---|
| Carpentry hours | 4 | 3 | 240 |
| Painting hours | 2 | 1 | 100 |

How many tables and chairs should the workshop make each week to earn the most profit?

MODEL

    Decision variables:  x = tables per week,  y = chairs per week
    
    maximize     70x + 50y                    (total profit)
    subject to    4x + 3y  ≤ 240              (carpentry hours)
                  2x +  y  ≤ 100              (painting hours)
                  x, y ≥ 0

Concepts: ConcreteModel, Var, NonNegativeReals, Objective, maximize, Constraint, SolverFactory, value
Solvers:  highs

Author: Mahir Absar Khan
"""
# Load Pyomo's modeling tools under the short name `pyo`. Every Pyomo object is reached as
# `pyo.Something`.
import pyomo.environ as pyo

# Create an empty concrete model: a container that will hold variables, objective and
# constraints, with data known right now.
model = pyo.ConcreteModel()

# Decision variable `x` = number of tables. `within=NonNegativeReals` means x ≥ 0 and may be
# fractional.
model.x = pyo.Var(within=pyo.NonNegativeReals)
# Decision variable `y` = number of chairs, also ≥ 0.
model.y = pyo.Var(within=pyo.NonNegativeReals)

# Declare the objective function and attach it to the model under the name `profit`.
model.profit = pyo.Objective(
    # `expr` is the algebraic expression to optimize: 70 per table plus 50 per chair.
    expr=70 * model.x + 50 * model.y,
    # We want the largest profit, so the sense is `maximize` (the default would be
    # `minimize`).
    sense=pyo.maximize,
)

# Carpentry hours used cannot exceed the 240 available.
model.carpentry = pyo.Constraint(expr=4 * model.x + 3 * model.y <= 240)
# Painting hours used cannot exceed the 100 available.
model.painting = pyo.Constraint(expr=2 * model.x + 1 * model.y <= 100)

# Ask Pyomo for the HiGHS solver (free, installed with `pip install highspy`). Pyomo only
# *builds* models; a solver *solves* them.
solver = pyo.SolverFactory("highs")
# Send the model to HiGHS. When it returns, the optimal values are loaded back into the
# variables.
result = solver.solve(model)

# Always check *why* the solver stopped. `optimal` means a proven best solution was found.
print("Solver status :", result.solver.termination_condition)
# `pyo.value()` turns a Pyomo variable into an ordinary Python number.
print("Tables (x)    :", pyo.value(model.x))
# Same for the chairs.
print("Chairs (y)    :", pyo.value(model.y))
print("Max profit $  :", pyo.value(model.profit)) #: The objective can be evaluated the same way: it computes 70x + 50y at the solution.
