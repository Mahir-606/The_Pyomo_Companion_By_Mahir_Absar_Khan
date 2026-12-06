"""
The Pyomo Companion, Example H09 (Hard)
The Pooling Problem: Local vs Global Optimization (Haverly)

A small refinery blending model where local solvers get stuck. See why global
optimization matters.

PROBLEM

The classic Haverly pooling problem. Crudes A (3% sulfur, $6/bbl) and B (1% sulfur, $16/bbl) must be mixed in a pool before being blended with crude C (2% sulfur, $10/bbl) into two products:

- Product X: sells at $9/bbl, at most 100 bbl demand, sulfur ≤ 2.5%
- Product Y: sells at $15/bbl, at most 200 bbl demand, sulfur ≤ 1.5%

The pool's sulfur quality *q* is unknown: it depends on the A/B mix. That makes quality × flow terms bilinear and the problem nonconvex. Maximize profit with a local solver from many starting points, then with a global solver.

MODEL

    Flows: A, B (into pool), px, py (pool → X, Y), cx, cy (C → X, Y),  pool quality q
    
    maximize   9(px + cx) + 15(py + cy) − 6A − 16B − 10(cx + cy)
    s.t.       A + B = px + py                         (pool mass balance)
               3A + 1B = q·(px + py)                   (pool sulfur balance: bilinear)
               q·px + 2cx ≤ 2.5·(px + cx)              (X spec: bilinear)
               q·py + 2cy ≤ 1.5·(py + cy)              (Y spec: bilinear)
               px + cx ≤ 100,   py + cy ≤ 200,   1 ≤ q ≤ 3

Concepts: bilinear constraints, nonconvexity, multi-start Ipopt, global solver Couenne, solver comparison
Solvers:  ipopt, couenne

Author: Mahir Absar Khan
"""
# Random starting points.
import random
# Import Pyomo.
import pyomo.environ as pyo

# Model factory.
def haverly():
    m = pyo.ConcreteModel()
    # Crude flows into the pool.
    m.A = pyo.Var(bounds=(0, 300)); m.B = pyo.Var(bounds=(0, 300))
    # Pool → products.
    m.px = pyo.Var(bounds=(0, 100)); m.py = pyo.Var(bounds=(0, 200))
    # Crude C → products.
    m.cx = pyo.Var(bounds=(0, 100)); m.cy = pyo.Var(bounds=(0, 200))
    # Pool sulfur %. Bounds come from the crude qualities.
    m.q = pyo.Var(bounds=(1, 3))
    m.profit = pyo.Objective(sense=pyo.maximize, expr=
        9 * (m.px + m.cx) + 15 * (m.py + m.cy) - 6 * m.A - 16 * m.B - 10 * (m.cx + m.cy))
    # Linear mass balance.
    m.mass = pyo.Constraint(expr=m.A + m.B == m.px + m.py)
    # Bilinear q·flow.
    m.sulfur = pyo.Constraint(expr=3 * m.A + 1 * m.B == m.q * (m.px + m.py))
    # Bilinear quality spec for X.
    m.specX = pyo.Constraint(expr=m.q * m.px + 2 * m.cx <= 2.5 * (m.px + m.cx))
    # Bilinear quality spec for Y.
    m.specY = pyo.Constraint(expr=m.q * m.py + 2 * m.cy <= 1.5 * (m.py + m.cy))
    m.demX = pyo.Constraint(expr=m.px + m.cx <= 100)
    m.demY = pyo.Constraint(expr=m.py + m.cy <= 200)
    return m

# Reproducible starts.
random.seed(1)
ipopt = pyo.SolverFactory("ipopt")
# Count how often each local optimum appears.
found = {}
# 20 random starts.
for trial in range(20):
    m = haverly()
    # component_data_objects iterates over every scalar variable in the model.
    for v in m.component_data_objects(pyo.Var):
        # Random start inside the bounds.
        v.set_value(random.uniform(v.lb, v.ub))
    ipopt.solve(m)
    val = round(pyo.value(m.profit))
    found[val] = found.get(val, 0) + 1
print("Ipopt local optima found (profit: times):", dict(sorted(found.items())))

# Fresh model for the global solver.
g = haverly()
# Couenne: spatial branch-and-bound, proves global optimality for nonconvex MINLP/NLP.
res = pyo.SolverFactory("couenne").solve(g)
print(f"Couenne global optimum: profit = {pyo.value(g.profit):.1f} ({res.solver.termination_condition})")
print(f"  A={pyo.value(g.A):.0f}, B={pyo.value(g.B):.0f}, pool q={pyo.value(g.q):.2f}%, "
      f"py={pyo.value(g.py):.0f}, cy={pyo.value(g.cy):.0f}, px={pyo.value(g.px):.0f}, cx={pyo.value(g.cx):.0f}")
