"""
The Pyomo Companion, Example E06 (Easy)
Blending: Ratio Constraints Made Linear

Mix ingredients for animal feed that meets percentage specs at minimum cost.

PROBLEM

A mill must produce 1,000 kg of animal feed from three ingredients. The feed must contain at least 20% protein and at most 6% fibre.

| Ingredient | Cost ($/kg) | Protein (%) | Fibre (%) | Max available (kg) |
|---|---|---|---|---|
| Corn | 0.30 | 9 | 2 | 800 |
| Soybean meal | 0.90 | 44 | 7 | 500 |
| Wheat bran | 0.25 | 15 | 11 | 400 |

Find the cheapest blend.

MODEL

    minimize     Σ_i cost[i]·kg[i]
    subject to   Σ_i kg[i] = 1000
                 Σ_i protein[i]·kg[i] ≥ 0.20 · 1000        ("% of total" written linearly)
                 Σ_i fibre[i]·kg[i]   ≤ 0.06 · 1000
                 0 ≤ kg[i] ≤ avail[i]

Concepts: Param, ratio constraints linearized, Constraint with rule, equality constraint
Solvers:  highs

Author: Mahir Absar Khan
"""
# Import Pyomo.
import pyomo.environ as pyo

# One dict per ingredient: cost, protein fraction, fibre fraction, availability.
data = {
    "Corn":        dict(cost=0.30, protein=0.09, fibre=0.02, avail=800),
    "SoybeanMeal": dict(cost=0.90, protein=0.44, fibre=0.07, avail=500),
    "WheatBran":   dict(cost=0.25, protein=0.15, fibre=0.11, avail=400),
}
# Batch size in kg.
TOTAL = 1000

# New model.
m = pyo.ConcreteModel()
# Set of ingredients.
m.I = pyo.Set(initialize=data.keys())

# A bounds rule returns (lower, upper) for each index.
def bounds_rule(m, i):
    # Each ingredient: between 0 and its availability.
    return (0, data[i]["avail"])
# kg[i] used of ingredient i, with per-index bounds.
m.kg = pyo.Var(m.I, bounds=bounds_rule)

# Minimize ingredient cost.
m.cost = pyo.Objective(expr=sum(data[i]["cost"] * m.kg[i] for i in m.I))

# The blend must weigh exactly 1,000 kg.
m.batch = pyo.Constraint(expr=sum(m.kg[i] for i in m.I) == TOTAL)
# At least 20% of the batch is protein.
m.protein = pyo.Constraint(expr=sum(data[i]["protein"] * m.kg[i] for i in m.I) >= 0.20 * TOTAL)
# At most 6% of the batch is fibre.
m.fibre = pyo.Constraint(expr=sum(data[i]["fibre"] * m.kg[i] for i in m.I) <= 0.06 * TOTAL)

# Solve.
pyo.SolverFactory("highs").solve(m)

# Optimal cost.
print(f"Cost of 1000 kg: ${pyo.value(m.cost):.2f}")
# Report each ingredient's share.
for i in m.I:
    kg = pyo.value(m.kg[i])
    # `:5.1%` formats a fraction as a percentage.
    print(f"  {i:12s} {kg:7.1f} kg  ({kg / TOTAL:5.1%})")
# `.body` is the left-hand side expression of a constraint.
print(f"  protein = {pyo.value(m.protein.body) / TOTAL:.1%}, fibre = {pyo.value(m.fibre.body) / TOTAL:.1%}")
