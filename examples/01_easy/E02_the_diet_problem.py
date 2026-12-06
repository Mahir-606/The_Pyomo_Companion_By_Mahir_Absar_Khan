"""
The Pyomo Companion, Example E02 (Easy)
The Diet Problem: Sets, Parameters and Rules

Choose cheap foods that meet nutrition targets. Introduces indexed components: the way
real models scale.

PROBLEM

A student wants the cheapest daily menu built from five foods that still meets these targets: at least 2,000 kcal, at least 55 g protein, at least 800 mg calcium, and at most 10 servings in total. Fractional servings are allowed.

| Food | Cost ($/serving) | kcal | Protein (g) | Calcium (mg) |
|---|---|---|---|---|
| Oats | 0.30 | 150 | 5 | 20 |
| Milk | 0.25 | 120 | 8 | 300 |
| Eggs | 0.40 | 155 | 13 | 50 |
| Rice | 0.20 | 205 | 4 | 10 |
| Lentils | 0.35 | 230 | 18 | 40 |

MODEL

    Sets:        F = foods,  N = nutrients
    Parameters:  cost[f],  content[f,n],  min_req[n]
    Variable:    servings[f] ≥ 0
    
    minimize     Σ_f cost[f]·servings[f]
    subject to   Σ_f content[f,n]·servings[f] ≥ min_req[n]     ∀ n ∈ N
                 Σ_f servings[f] ≤ 10

Concepts: Set, Param, Var indexed, rule functions, sum
Solvers:  highs

Author: Mahir Absar Khan
"""
# Import Pyomo.
import pyomo.environ as pyo

# Plain Python list of food names. These become the index of our variables.
foods = ["Oats", "Milk", "Eggs", "Rice", "Lentils"]
# The nutrients we track.
nutrients = ["kcal", "protein", "calcium"]
# A dictionary mapping each food to its cost per serving.
cost = {"Oats": 0.30, "Milk": 0.25, "Eggs": 0.40, "Rice": 0.20, "Lentils": 0.35}
# A dictionary keyed by tuples (food, nutrient): the shape Pyomo expects for 2-D parameters.
content = {
    # One row of the table per line, written as (food, nutrient): value.
    ("Oats", "kcal"): 150, ("Oats", "protein"): 5, ("Oats", "calcium"): 20,
    ("Milk", "kcal"): 120, ("Milk", "protein"): 8, ("Milk", "calcium"): 300,
    ("Eggs", "kcal"): 155, ("Eggs", "protein"): 13, ("Eggs", "calcium"): 50,
    ("Rice", "kcal"): 205, ("Rice", "protein"): 4, ("Rice", "calcium"): 10,
    ("Lentils", "kcal"): 230, ("Lentils", "protein"): 18, ("Lentils", "calcium"): 40,
}
# Daily minimum for each nutrient.
min_req = {"kcal": 2000, "protein": 55, "calcium": 800}

# Create the model. The optional `name` appears in printouts.
m = pyo.ConcreteModel(name="Diet")
# A Pyomo Set of foods. Indexed components loop over sets.
m.F = pyo.Set(initialize=foods)
# A Set of nutrients.
m.N = pyo.Set(initialize=nutrients)

# A Param indexed by F: one fixed number per food, filled from the dict.
m.cost = pyo.Param(m.F, initialize=cost)
# A 2-D Param indexed by F × N, filled from the tuple-keyed dict.
m.content = pyo.Param(m.F, m.N, initialize=content)
# Minimum requirement per nutrient.
m.min_req = pyo.Param(m.N, initialize=min_req)

# One variable per food: `m.servings["Milk"]`, `m.servings["Eggs"]`, and so on.
m.servings = pyo.Var(m.F, within=pyo.NonNegativeReals)

# A rule is a normal Python function that receives the model and returns an expression.
def total_cost_rule(m):
    # Python's `sum` with a generator builds Σ cost·servings over all foods.
    return sum(m.cost[f] * m.servings[f] for f in m.F)
# Pass the rule (no parentheses!). Pyomo calls it once to build the objective.
m.total_cost = pyo.Objective(rule=total_cost_rule, sense=pyo.minimize)

# For an *indexed* constraint, the rule gets the model plus one index value `n`.
def nutrient_rule(m, n):
    # Total nutrient n from all foods must reach the minimum.
    return sum(m.content[f, n] * m.servings[f] for f in m.F) >= m.min_req[n]
# Pyomo calls `nutrient_rule` once for every n in N, creating 3 constraints.
m.nutrition = pyo.Constraint(m.N, rule=nutrient_rule)

# A single (non-indexed) constraint written directly with `expr`.
m.max_servings = pyo.Constraint(expr=sum(m.servings[f] for f in m.F) <= 10)

# Create the solver and solve in one line.
pyo.SolverFactory("highs").solve(m)

# Format the optimal cost to 2 decimals.
print(f"Minimum daily cost: ${pyo.value(m.total_cost):.2f}")
# Loop over the food set to report the menu.
for f in m.F:
    # Skip foods at (numerically) zero; solvers return tiny values like 1e-12.
    if pyo.value(m.servings[f]) > 1e-6:
        # Print the food name padded to 8 characters and its servings.
        print(f"  {f:8s}: {pyo.value(m.servings[f]):.2f} servings")
# Check how much of each nutrient the menu delivers.
for n in m.N:
    # Evaluate the left-hand side of the nutrient constraint numerically.
    got = sum(pyo.value(m.content[f, n] * m.servings[f]) for f in m.F)
    # Compare with the requirement.
    print(f"  {n:8s}: {got:7.1f}  (need ≥ {m.min_req[n]})")
