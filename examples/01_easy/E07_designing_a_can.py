"""
The Pyomo Companion, Example E07 (Easy)
Designing a Can: Your First Nonlinear Program

Minimize the metal needed for a 500 cm³ can. Nonlinear objective and constraint solved
with Ipopt.

PROBLEM

A beverage company wants a cylindrical can holding exactly 500 cm³ that uses the least metal, meaning the smallest surface area (top + bottom + side). Find the radius *r* and height *h*.

MODEL

    minimize     2πr² + 2πrh                (surface area)
    subject to   πr²h = 500                  (volume)
                 0.5 ≤ r ≤ 20,   0.5 ≤ h ≤ 50

Concepts: Var with bounds and initialize, nonlinear expressions, Ipopt, local optimum
Solvers:  ipopt

Author: Mahir Absar Khan
"""
# Python's math module, for π and the analytic check.
import math
# Import Pyomo.
import pyomo.environ as pyo

# Required volume in cm³.
V = 500.0

# New model.
m = pyo.ConcreteModel()
# Radius with bounds and a starting guess. Nonlinear solvers need a starting point.
m.r = pyo.Var(bounds=(0.5, 20), initialize=3.0)
# Height, also bounded and initialized.
m.h = pyo.Var(bounds=(0.5, 50), initialize=10.0)

# `` is power. r² and r·h make this objective nonlinear.
m.area = pyo.Objective(expr=2 * math.pi * m.r**2 + 2 * math.pi * m.r * m.h)
# A nonlinear equality: the volume must be exactly 500.
m.volume = pyo.Constraint(expr=math.pi * m.r**2 * m.h == V)

# Ipopt is a free interior-point solver for smooth nonlinear problems.
result = pyo.SolverFactory("ipopt").solve(m)
# Ipopt reports `optimal` for a *local* optimum.
print("Status:", result.solver.termination_condition)
# Optimal dimensions.
print(f"r = {pyo.value(m.r):.4f} cm,  h = {pyo.value(m.h):.4f} cm")
# Minimum metal area.
print(f"area = {pyo.value(m.area):.2f} cm²")

# Calculus gives r* = (V / 2π)^(1/3) and h* = 2r*.
r_exact = (V / (2 * math.pi)) ** (1 / 3)
print(f"calculus check: r* = {r_exact:.4f},  h* = {2 * r_exact:.4f}") #: Compare the solver with the textbook answer.
