"""
The Pyomo Companion, Example M05 (Medium)
Minimum-Cost Network Flow: Sets of Arcs

Route goods through a network with capacities using a Set of (from, to) arcs.

PROBLEM

A product flows from two plants (P1, P2) through two hubs (H1, H2) to three cities (C1–C3). Each arc has a cost per unit and a capacity. Plant supplies: P1 = 60, P2 = 40. City demands: C1 = 30, C2 = 40, C3 = 30. Find the cheapest flow.

| Arc | Cost | Capacity | | Arc | Cost | Capacity |
|---|---|---|---|---|---|---|
| P1→H1 | 2 | 50 | | H1→C2 | 4 | 40 |
| P1→H2 | 4 | 40 | | H2→C2 | 2 | 30 |
| P2→H1 | 3 | 30 | | H2→C3 | 3 | 40 |
| P2→H2 | 1 | 40 | | H1→H2 | 1 | 20 |
| H1→C1 | 3 | 40 | | P1→C1 | 7 | 20 |

MODEL

    Arcs A ⊆ N × N,   b[n] = supply (+) or demand (−),   0 ≤ f[i,j] ≤ cap[i,j]
    
    minimize   Σ_(i,j)∈A cost[i,j]·f[i,j]
    s.t.       Σ_(n,j)∈A f[n,j] − Σ_(i,n)∈A f[i,n] = b[n]     ∀ n ∈ N   (flow out − flow in)

Concepts: Set with dimen=2, filtering sets inside rules, node balance, arc capacities
Solvers:  highs

Author: Mahir Absar Khan
"""
# Import Pyomo.
import pyomo.environ as pyo

# {(from, to): (cost, capacity)}.
arcs = {("P1", "H1"): (2, 50), ("P1", "H2"): (4, 40), ("P2", "H1"): (3, 30),
        ("P2", "H2"): (1, 40), ("H1", "C1"): (3, 40), ("H1", "C2"): (4, 40),
        ("H2", "C2"): (2, 30), ("H2", "C3"): (3, 40), ("H1", "H2"): (1, 20),
        ("P1", "C1"): (7, 20)}
# Net supply: positive = source, negative = sink, 0 = transit.
b = {"P1": 60, "P2": 40, "H1": 0, "H2": 0, "C1": -30, "C2": -40, "C3": -30}

# New model.
m = pyo.ConcreteModel()
# Nodes.
m.N = pyo.Set(initialize=b.keys())
# A 2-dimensional set of arcs. `within=m.N * m.N` validates that endpoints are real nodes.
m.A = pyo.Set(within=m.N * m.N, initialize=arcs.keys())
# Cost per arc.
m.cost = pyo.Param(m.A, initialize={a: v[0] for a, v in arcs.items()})
# Capacity per arc.
m.cap = pyo.Param(m.A, initialize={a: v[1] for a, v in arcs.items()})
# Flow on each arc, bounded by capacity. A 2-D set gives the rule two index arguments.
m.f = pyo.Var(m.A, bounds=lambda m, i, j: (0, m.cap[i, j]))

# Iterating over `m.A` yields tuples; `m.f[a]` accepts the tuple directly.
m.total = pyo.Objective(expr=sum(m.cost[a] * m.f[a] for a in m.A))

# Flow conservation at every node.
@m.Constraint(m.N)
def balance(m, n):
    # Arcs leaving n (filter by tail node).
    out_flow = sum(m.f[i, j] for (i, j) in m.A if i == n)
    # Arcs entering n (filter by head node).
    in_flow = sum(m.f[i, j] for (i, j) in m.A if j == n)
    # Out − in = net supply.
    return out_flow - in_flow == b[n]

# Solve.
pyo.SolverFactory("highs").solve(m)
print("Minimum cost:", pyo.value(m.total))
# Show used arcs and whether they are saturated.
for (i, j) in m.A:
    f = pyo.value(m.f[i, j])
    if f > 1e-6:
        full = "  (at capacity)" if abs(f - m.cap[i, j]) < 1e-6 else ""
        print(f"  {i} -> {j}: {f:4.0f}{full}")
