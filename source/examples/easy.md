@@@ e01
title: The Furniture Workshop: Your First Linear Program
concepts: ConcreteModel, Var, NonNegativeReals, Objective, maximize, Constraint, SolverFactory, value
summary: Two products, two scarce resources, one profit to maximize. The smallest complete Pyomo model.
@@@
## Problem
A small workshop makes **tables** and **chairs**. Each table earns a profit of **$70** and each chair **$50**.

| Resource | Table needs | Chair needs | Available per week |
|---|---|---|---|
| Carpentry hours | 4 | 3 | 240 |
| Painting hours | 2 | 1 | 100 |

How many tables and chairs should the workshop make each week to earn the most profit?

## Mathematical model
```model
Decision variables:  x = tables per week,  y = chairs per week

maximize     70x + 50y                    (total profit)
subject to    4x + 3y  ≤ 240              (carpentry hours)
              2x +  y  ≤ 100              (painting hours)
              x, y ≥ 0
```

## Code
```python
import pyomo.environ as pyo                        #: Load Pyomo's modeling tools under the short name `pyo`. Every Pyomo object is reached as `pyo.Something`.
                                                   
model = pyo.ConcreteModel()                        #: Create an empty **concrete** model: a container that will hold variables, objective and constraints, with data known right now.
                                                   
model.x = pyo.Var(within=pyo.NonNegativeReals)     #: Decision variable `x` = number of tables. `within=NonNegativeReals` means x ≥ 0 and may be fractional.
model.y = pyo.Var(within=pyo.NonNegativeReals)     #: Decision variable `y` = number of chairs, also ≥ 0.
                                                   
model.profit = pyo.Objective(                      #: Declare the objective function and attach it to the model under the name `profit`.
    expr=70 * model.x + 50 * model.y,              #: `expr` is the algebraic expression to optimize: 70 per table plus 50 per chair.
    sense=pyo.maximize,                            #: We want the largest profit, so the sense is `maximize` (the default would be `minimize`).
)                                                  
                                                   
model.carpentry = pyo.Constraint(expr=4 * model.x + 3 * model.y <= 240)  #: Carpentry hours used cannot exceed the 240 available.
model.painting = pyo.Constraint(expr=2 * model.x + 1 * model.y <= 100)   #: Painting hours used cannot exceed the 100 available.
                                                   
solver = pyo.SolverFactory("highs")                #: Ask Pyomo for the HiGHS solver (free, installed with `pip install highspy`). Pyomo only *builds* models; a solver *solves* them.
result = solver.solve(model)                       #: Send the model to HiGHS. When it returns, the optimal values are loaded back into the variables.
                                                   
print("Solver status :", result.solver.termination_condition)  #: Always check *why* the solver stopped. `optimal` means a proven best solution was found.
print("Tables (x)    :", pyo.value(model.x))      #: `pyo.value()` turns a Pyomo variable into an ordinary Python number.
print("Chairs (y)    :", pyo.value(model.y))      #: Same for the chairs.
print("Max profit $  :", pyo.value(model.profit)) #: The objective can be evaluated the same way: it computes 70x + 50y at the solution.
```

## Understanding the result
The workshop should make **30 tables and 40 chairs**, earning **$4,100**. Both constraints are *binding* (fully used): 4·30 + 3·40 = 240 carpentry hours and 2·30 + 40 = 100 painting hours. In linear programming the optimum always sits at a **corner (vertex)** of the feasible region, here the corner where the two resource lines cross.

Every Pyomo model you ever write follows the same five steps you just saw: **create model → add variables → add objective → add constraints → solve and read values.**

## Try it yourself
- Raise the chair profit to $60. Does the plan change? (Hint: the corner can switch.)
- Add a market limit: no more than 35 chairs can be sold. Write it as a new `pyo.Constraint`.
- Make the variables integers with `within=pyo.NonNegativeIntegers` and compare.

@@@ e02
title: The Diet Problem: Sets, Parameters and Rules
concepts: Set, Param, Var indexed, rule functions, sum
summary: Choose cheap foods that meet nutrition targets. Introduces indexed components: the way real models scale.
@@@
## Problem
A student wants the **cheapest** daily menu built from five foods that still meets these targets: at least **2,000 kcal**, at least **55 g protein**, at least **800 mg calcium**, and at most **10 servings** in total. Fractional servings are allowed.

| Food | Cost ($/serving) | kcal | Protein (g) | Calcium (mg) |
|---|---|---|---|---|
| Oats | 0.30 | 150 | 5 | 20 |
| Milk | 0.25 | 120 | 8 | 300 |
| Eggs | 0.40 | 155 | 13 | 50 |
| Rice | 0.20 | 205 | 4 | 10 |
| Lentils | 0.35 | 230 | 18 | 40 |

## Mathematical model
```model
Sets:        F = foods,  N = nutrients
Parameters:  cost[f],  content[f,n],  min_req[n]
Variable:    servings[f] ≥ 0

minimize     Σ_f cost[f]·servings[f]
subject to   Σ_f content[f,n]·servings[f] ≥ min_req[n]     ∀ n ∈ N
             Σ_f servings[f] ≤ 10
```

## Code
```python
import pyomo.environ as pyo                                       #: Import Pyomo.
                                                                  
foods = ["Oats", "Milk", "Eggs", "Rice", "Lentils"]               #: Plain Python list of food names. These become the index of our variables.
nutrients = ["kcal", "protein", "calcium"]                        #: The nutrients we track.
cost = {"Oats": 0.30, "Milk": 0.25, "Eggs": 0.40, "Rice": 0.20, "Lentils": 0.35}  #: A dictionary mapping each food to its cost per serving.
content = {                                                       #: A dictionary keyed by **tuples** (food, nutrient): the shape Pyomo expects for 2-D parameters.
    ("Oats", "kcal"): 150, ("Oats", "protein"): 5, ("Oats", "calcium"): 20,  #: One row of the table per line, written as (food, nutrient): value.
    ("Milk", "kcal"): 120, ("Milk", "protein"): 8, ("Milk", "calcium"): 300,
    ("Eggs", "kcal"): 155, ("Eggs", "protein"): 13, ("Eggs", "calcium"): 50,
    ("Rice", "kcal"): 205, ("Rice", "protein"): 4, ("Rice", "calcium"): 10,
    ("Lentils", "kcal"): 230, ("Lentils", "protein"): 18, ("Lentils", "calcium"): 40,
}                                                                 
min_req = {"kcal": 2000, "protein": 55, "calcium": 800}           #: Daily minimum for each nutrient.
                                                                  
m = pyo.ConcreteModel(name="Diet")                                #: Create the model. The optional `name` appears in printouts.
m.F = pyo.Set(initialize=foods)                                   #: A Pyomo **Set** of foods. Indexed components loop over sets.
m.N = pyo.Set(initialize=nutrients)                               #: A Set of nutrients.
                                                                  
m.cost = pyo.Param(m.F, initialize=cost)                          #: A **Param** indexed by F: one fixed number per food, filled from the dict.
m.content = pyo.Param(m.F, m.N, initialize=content)               #: A 2-D Param indexed by F × N, filled from the tuple-keyed dict.
m.min_req = pyo.Param(m.N, initialize=min_req)                    #: Minimum requirement per nutrient.
                                                                  
m.servings = pyo.Var(m.F, within=pyo.NonNegativeReals)            #: One variable **per food**: `m.servings["Milk"]`, `m.servings["Eggs"]`, and so on.
                                                                  
def total_cost_rule(m):                                           #: A **rule** is a normal Python function that receives the model and returns an expression.
    return sum(m.cost[f] * m.servings[f] for f in m.F)            #: Python's `sum` with a generator builds Σ cost·servings over all foods.
m.total_cost = pyo.Objective(rule=total_cost_rule, sense=pyo.minimize)  #: Pass the rule (no parentheses!). Pyomo calls it once to build the objective.
                                                                  
def nutrient_rule(m, n):                                          #: For an *indexed* constraint, the rule gets the model **plus one index value** `n`.
    return sum(m.content[f, n] * m.servings[f] for f in m.F) >= m.min_req[n]  #: Total nutrient n from all foods must reach the minimum.
m.nutrition = pyo.Constraint(m.N, rule=nutrient_rule)             #: Pyomo calls `nutrient_rule` once for every n in N, creating 3 constraints.
                                                                  
m.max_servings = pyo.Constraint(expr=sum(m.servings[f] for f in m.F) <= 10)  #: A single (non-indexed) constraint written directly with `expr`.
                                                                  
pyo.SolverFactory("highs").solve(m)                               #: Create the solver and solve in one line.
                                                                  
print(f"Minimum daily cost: ${pyo.value(m.total_cost):.2f}")      #: Format the optimal cost to 2 decimals.
for f in m.F:                                                     #: Loop over the food set to report the menu.
    if pyo.value(m.servings[f]) > 1e-6:                           #: Skip foods at (numerically) zero; solvers return tiny values like 1e-12.
        print(f"  {f:8s}: {pyo.value(m.servings[f]):.2f} servings")  #: Print the food name padded to 8 characters and its servings.
for n in m.N:                                                     #: Check how much of each nutrient the menu delivers.
    got = sum(pyo.value(m.content[f, n] * m.servings[f]) for f in m.F)  #: Evaluate the left-hand side of the nutrient constraint numerically.
    print(f"  {n:8s}: {got:7.1f}  (need ≥ {m.min_req[n]})")       #: Compare with the requirement.
```

## Understanding the result
The cheapest menu costs **$2.79**: about 1.9 servings of **milk** (the cheapest calcium), 3.5 of **rice** (the cheapest calories) and 4.6 of **lentils**. Three constraints are binding: calories, calcium and the **10-serving cap**. The cap is what pulls lentils in, because they pack 230 kcal into a serving. Protein ends at 112 g, far above 55 g, so in this menu protein is "free". Notice how the code never mentions "Milk" inside the model. Rules loop over sets, so you can add 500 foods by changing only the data.

## Try it yourself
- Add a maximum of 3 servings of any single food (`Var(..., bounds=(0, 3))`).
- Add a nutrient "fiber" to the data. Which lines of model code must change? (Answer: none.)

@@@ e03
title: The Transportation Problem: Two-Dimensional Indexing
concepts: Var over two sets, Constraint over a set, dictionary data, sum over one index
summary: Ship goods from warehouses to stores at minimum cost. A classic network LP.
@@@
## Problem
Three warehouses (W1–W3) supply four stores (S1–S4). Supplies: W1 = 300, W2 = 400, W3 = 500 units. Demands: S1 = 250, S2 = 350, S3 = 400, S4 = 200. Shipping cost per unit:

| | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| W1 | 8 | 6 | 10 | 9 |
| W2 | 9 | 12 | 13 | 7 |
| W3 | 14 | 9 | 16 | 5 |

Find the cheapest shipping plan that meets every store's demand without exceeding any warehouse's supply.

## Mathematical model
```model
minimize     Σ_i Σ_j c[i,j]·x[i,j]
subject to   Σ_j x[i,j] ≤ supply[i]     ∀ i   (each warehouse)
             Σ_i x[i,j] ≥ demand[j]     ∀ j   (each store)
             x[i,j] ≥ 0
```

## Code
```python
import pyomo.environ as pyo                                      #: Import Pyomo.
                                                                 
supply = {"W1": 300, "W2": 400, "W3": 500}                       #: Units available at each warehouse.
demand = {"S1": 250, "S2": 350, "S3": 400, "S4": 200}            #: Units required at each store.
rows = {"W1": [8, 6, 10, 9], "W2": [9, 12, 13, 7], "W3": [14, 9, 16, 5]}  #: The cost table typed row by row, the way it appears on paper.
cost = {(w, s): rows[w][k] for w in supply for k, s in enumerate(demand)}  #: Convert to a {(warehouse, store): cost} dict with a comprehension.
                                                                 
m = pyo.ConcreteModel()                                          #: New model.
m.W = pyo.Set(initialize=supply.keys())                          #: Set of warehouses, taken from the dict keys.
m.S = pyo.Set(initialize=demand.keys())                          #: Set of stores.
m.x = pyo.Var(m.W, m.S, within=pyo.NonNegativeReals)             #: x[w, s] = units shipped from w to s. Indexed by **two** sets → 3×4 = 12 variables.
                                                                 
m.cost = pyo.Objective(                                          #: Total shipping cost.
    expr=sum(cost[w, s] * m.x[w, s] for w in m.W for s in m.S),  #: Double loop inside `sum`: every (w, s) pair contributes cost × flow.
    sense=pyo.minimize,                                          #: We minimize.
)                                                                
                                                                 
@m.Constraint(m.W)                                               #: **Decorator style**: `@m.Constraint(m.W)` creates an indexed constraint named after the function below.
def supply_limit(m, w):                                          #: The function name `supply_limit` becomes `m.supply_limit`.
    return sum(m.x[w, s] for s in m.S) <= supply[w]              #: Everything leaving warehouse w must not exceed its supply.
                                                                 
@m.Constraint(m.S)                                               #: Another decorated constraint, indexed by stores.
def meet_demand(m, s):                                           #: One constraint per store.
    return sum(m.x[w, s] for w in m.W) >= demand[s]              #: Everything arriving at store s must cover its demand.
                                                                 
res = pyo.SolverFactory("highs").solve(m)                        #: Solve.
print("Status:", res.solver.termination_condition)               #: Confirm optimality.
print("Minimum cost:", pyo.value(m.cost))                        #: Optimal total cost.
print("Shipments (only non-zero):")                              #: Header for the shipping plan.
for w in m.W:                                                    #: Loop over every route...
    for s in m.S:                                                
        q = pyo.value(m.x[w, s])                                 #: ...read the flow...
        if q > 1e-6:                                             #: ...and print only routes that are used.
            print(f"  {w} -> {s}: {q:6.0f} units  @ ${cost[w, s]}")
```

## Understanding the result
Total supply (300 + 400 + 500 = 1,200) exactly equals total demand (1,200), so every warehouse ships everything it has. The cheapest plan costs **$10,700** and uses only **6 of 12 routes**. An optimal transportation solution never needs more than (number of warehouses + number of stores − 1) routes. Also notice that the answer came out in whole numbers even though we allowed fractions. Transportation problems with integer data have this **integrality property**, so they never need integer variables.

## Try it yourself
- Increase W3's supply to 600. Which constraint becomes non-binding?
- Forbid the route W2→S3 with `m.x["W2", "S3"].fix(0)`.

@@@ e04
title: The Assignment Problem: Binary Variables
concepts: Binary, decorator constraints, reading binary solutions, round()
summary: Assign four workers to four jobs, one each, to minimize total time.
@@@
## Problem
Four workers must be assigned to four jobs, **one worker per job and one job per worker**. The hours each worker needs for each job:

| | Weld | Paint | Assemble | Inspect |
|---|---|---|---|---|
| Asha | 9 | 2 | 7 | 8 |
| Bilal | 6 | 4 | 3 | 7 |
| Chen | 5 | 8 | 1 | 8 |
| Dina | 7 | 6 | 9 | 4 |

Minimize the total hours.

## Mathematical model
```model
x[w,j] ∈ {0,1}   (1 if worker w does job j)

minimize     Σ_w Σ_j hours[w,j]·x[w,j]
subject to   Σ_j x[w,j] = 1     ∀ w     (each worker gets one job)
             Σ_w x[w,j] = 1     ∀ j     (each job gets one worker)
```

## Code
```python
import pyomo.environ as pyo                                          #: Import Pyomo.
                                                                     
workers = ["Asha", "Bilal", "Chen", "Dina"]                          #: Row labels.
jobs = ["Weld", "Paint", "Assemble", "Inspect"]                      #: Column labels.
table = [[9, 2, 7, 8], [6, 4, 3, 7], [5, 8, 1, 8], [7, 6, 9, 4]]     #: Hours as a nested list (rows = workers).
hours = {(w, j): table[a][b] for a, w in enumerate(workers) for b, j in enumerate(jobs)}  #: Turn the grid into a {(worker, job): hours} dictionary.
                                                                     
m = pyo.ConcreteModel()                                              #: New model.
m.W = pyo.Set(initialize=workers)                                    #: Set of workers.
m.J = pyo.Set(initialize=jobs)                                       #: Set of jobs.
m.hours = pyo.Param(m.W, m.J, initialize=hours)                      #: Hours as a 2-D parameter.
m.x = pyo.Var(m.W, m.J, within=pyo.Binary)                           #: **Binary** variables can only be 0 or 1: perfect for yes/no decisions.
                                                                     
m.total = pyo.Objective(expr=sum(m.hours[w, j] * m.x[w, j] for w in m.W for j in m.J))  #: Minimize total hours (minimize is the default sense).
                                                                     
@m.Constraint(m.W)                                                   #: One constraint per worker...
def one_job_each(m, w):                                              
    return sum(m.x[w, j] for j in m.J) == 1                          #: ...exactly one job (`==` makes an equality constraint).
                                                                     
@m.Constraint(m.J)                                                   #: One constraint per job...
def one_worker_each(m, j):                                           
    return sum(m.x[w, j] for w in m.W) == 1                          #: ...exactly one worker.
                                                                     
pyo.SolverFactory("highs").solve(m)                                  #: HiGHS handles binary/integer variables with branch-and-bound.
                                                                     
print("Total hours:", pyo.value(m.total))                            #: Optimal objective.
for w in m.W:                                                        #: Report each worker's job.
    for j in m.J:                                                    
        if round(pyo.value(m.x[w, j])) == 1:                         #: Use `round()`: a solver may return 0.9999999 for a 1.
            print(f"  {w:6s} -> {j:9s} ({m.hours[w, j]} h)")         #: Print the assignment and its hours.
```

## Understanding the result
The minimum is **13 hours**: Asha paints (2), Bilal welds (6), Chen assembles (1) and Dina inspects (4). A brute-force search would need 4! = 24 checks. For 20 workers it would need 2.4 × 10¹⁸, while the model stays the same size and solves instantly. Like transportation problems, assignment problems have integral LP relaxations. Declaring the variables `Binary` is still the honest, readable choice.

## Try it yourself
- Chen cannot weld: add `m.x["Chen", "Weld"].fix(0)` before solving.
- Add a fifth job and let one worker take two jobs (change `== 1` to `<= 2` for workers).

@@@ e05
title: The 0-1 Knapsack: Choosing a Subset
concepts: Binary, Param with dict, objective with sum, list comprehension on results
summary: Pick research equipment that fits a budget and maximizes value.
@@@
## Problem
A lab has a **budget of $10,000** and is considering eight purchases. Each has a cost and a "value score" from the team. Which items should it buy to maximize total value within budget?

| Item | GPU | Sensor | Laptop | Printer | Drone | Microscope | Server | Camera |
|---|---|---|---|---|---|---|---|---|
| Cost ($) | 3,000 | 1,200 | 1,800 | 600 | 2,500 | 4,000 | 3,500 | 900 |
| Value | 9 | 4 | 5 | 2 | 6 | 8 | 7 | 3 |

## Mathematical model
```model
maximize     Σ_i value[i]·pick[i]
subject to   Σ_i cost[i]·pick[i] ≤ 10000
             pick[i] ∈ {0,1}
```

## Code
```python
import pyomo.environ as pyo                                       #: Import Pyomo.
                                                                  
cost = {"GPU": 3000, "Sensor": 1200, "Laptop": 1800, "Printer": 600,   #: Cost of each candidate item.
        "Drone": 2500, "Microscope": 4000, "Server": 3500, "Camera": 900}
value = {"GPU": 9, "Sensor": 4, "Laptop": 5, "Printer": 2,             #: Value score of each item.
         "Drone": 6, "Microscope": 8, "Server": 7, "Camera": 3}
budget = 10_000                                                   #: Underscores in numbers are just for readability in Python.
                                                                  
m = pyo.ConcreteModel()                                           #: New model.
m.I = pyo.Set(initialize=cost.keys())                             #: Set of items.
m.pick = pyo.Var(m.I, within=pyo.Binary)                          #: pick[i] = 1 if we buy item i.
                                                                  
m.value = pyo.Objective(expr=sum(value[i] * m.pick[i] for i in m.I), sense=pyo.maximize)  #: Maximize total value of chosen items.
m.budget = pyo.Constraint(expr=sum(cost[i] * m.pick[i] for i in m.I) <= budget)            #: Spend no more than the budget.
                                                                  
pyo.SolverFactory("highs").solve(m)                               #: Solve the integer program.
                                                                  
chosen = [i for i in m.I if pyo.value(m.pick[i]) > 0.5]           #: A list comprehension collects items whose variable is 1 (> 0.5 is a safe test).
spent = sum(cost[i] for i in chosen)                              #: Total money spent on the chosen items.
print("Buy:", ", ".join(chosen))                                  #: Print the shopping list.
print(f"Total value = {pyo.value(m.value):.0f},  spent = ${spent:,} of ${budget:,}")  #: `:,` adds thousands separators.
```

## Understanding the result
The model buys six items (GPU, sensor, laptop, printer, drone and camera) for a total value of **29 points**, spending the budget exactly. It skips the microscope even though it has the second-highest score: its $4,000 price would crowd out three cheaper items worth more together. Greedy "best value per dollar first" strategies often miss the optimum for knapsack problems. The integer program proves optimality instead. Knapsack constraints appear inside many bigger research models: budgets, capacities, time limits.

## Try it yourself
- Add a rule "if we buy the Drone we must buy the Camera": `m.dep = pyo.Constraint(expr=m.pick["Drone"] <= m.pick["Camera"])`.
- Allow at most 4 items in total.

@@@ e06
title: Blending: Ratio Constraints Made Linear
concepts: Param, ratio constraints linearized, Constraint with rule, equality constraint
summary: Mix ingredients for animal feed that meets percentage specs at minimum cost.
@@@
## Problem
A mill must produce **1,000 kg** of animal feed from three ingredients. The feed must contain **at least 20% protein** and **at most 6% fibre**.

| Ingredient | Cost ($/kg) | Protein (%) | Fibre (%) | Max available (kg) |
|---|---|---|---|---|
| Corn | 0.30 | 9 | 2 | 800 |
| Soybean meal | 0.90 | 44 | 7 | 500 |
| Wheat bran | 0.25 | 15 | 11 | 400 |

Find the cheapest blend.

## Mathematical model
```model
minimize     Σ_i cost[i]·kg[i]
subject to   Σ_i kg[i] = 1000
             Σ_i protein[i]·kg[i] ≥ 0.20 · 1000        ("% of total" written linearly)
             Σ_i fibre[i]·kg[i]   ≤ 0.06 · 1000
             0 ≤ kg[i] ≤ avail[i]
```

## Code
```python
import pyomo.environ as pyo                                    #: Import Pyomo.
                                                               
data = {                                                       #: One dict per ingredient: cost, protein fraction, fibre fraction, availability.
    "Corn":        dict(cost=0.30, protein=0.09, fibre=0.02, avail=800),
    "SoybeanMeal": dict(cost=0.90, protein=0.44, fibre=0.07, avail=500),
    "WheatBran":   dict(cost=0.25, protein=0.15, fibre=0.11, avail=400),
}                                                              
TOTAL = 1000                                                   #: Batch size in kg.
                                                               
m = pyo.ConcreteModel()                                        #: New model.
m.I = pyo.Set(initialize=data.keys())                          #: Set of ingredients.
                                                               
def bounds_rule(m, i):                                         #: A **bounds rule** returns (lower, upper) for each index.
    return (0, data[i]["avail"])                               #: Each ingredient: between 0 and its availability.
m.kg = pyo.Var(m.I, bounds=bounds_rule)                        #: kg[i] used of ingredient i, with per-index bounds.
                                                               
m.cost = pyo.Objective(expr=sum(data[i]["cost"] * m.kg[i] for i in m.I))  #: Minimize ingredient cost.
                                                               
m.batch = pyo.Constraint(expr=sum(m.kg[i] for i in m.I) == TOTAL)         #: The blend must weigh exactly 1,000 kg.
m.protein = pyo.Constraint(expr=sum(data[i]["protein"] * m.kg[i] for i in m.I) >= 0.20 * TOTAL)  #: At least 20% of the batch is protein.
m.fibre = pyo.Constraint(expr=sum(data[i]["fibre"] * m.kg[i] for i in m.I) <= 0.06 * TOTAL)      #: At most 6% of the batch is fibre.
                                                               
pyo.SolverFactory("highs").solve(m)                            #: Solve.
                                                               
print(f"Cost of 1000 kg: ${pyo.value(m.cost):.2f}")            #: Optimal cost.
for i in m.I:                                                  #: Report each ingredient's share.
    kg = pyo.value(m.kg[i])                                    
    print(f"  {i:12s} {kg:7.1f} kg  ({kg / TOTAL:5.1%})")      #: `:5.1%` formats a fraction as a percentage.
print(f"  protein = {pyo.value(m.protein.body) / TOTAL:.1%}, fibre = {pyo.value(m.fibre.body) / TOTAL:.1%}")  #: `.body` is the left-hand side expression of a constraint.
```

## Understanding the result
The specification "protein **percentage** ≥ 20%" is a *ratio*: (Σ protein·kg) / (Σ kg) ≥ 0.20. Ratios are non-linear, but because the batch size is fixed we multiply both sides by it and get a **linear** constraint. When the total is itself a variable, write Σ protein·kg ≥ 0.20·Σ kg, which is still linear. This trick appears constantly in blending, portfolio and diet models.

## Try it yourself
- Remove the fixed batch size and require Σ protein·kg ≥ 0.20·Σ kg with total ≥ 1000.
- Use `m.protein.body`, `m.protein.lower`, `m.protein.upper` to print every part of a constraint.

@@@ e07
title: Designing a Can: Your First Nonlinear Program
concepts: Var with bounds and initialize, nonlinear expressions, Ipopt, local optimum
summary: Minimize the metal needed for a 500 cm³ can. Nonlinear objective and constraint solved with Ipopt.
@@@
## Problem
A beverage company wants a cylindrical can holding exactly **500 cm³** that uses the **least metal**, meaning the smallest surface area (top + bottom + side). Find the radius *r* and height *h*.

## Mathematical model
```model
minimize     2πr² + 2πrh                (surface area)
subject to   πr²h = 500                  (volume)
             0.5 ≤ r ≤ 20,   0.5 ≤ h ≤ 50
```

## Code
```python
import math                                                           #: Python's math module, for π and the analytic check.
import pyomo.environ as pyo                                           #: Import Pyomo.
                                                                      
V = 500.0                                                             #: Required volume in cm³.
                                                                      
m = pyo.ConcreteModel()                                               #: New model.
m.r = pyo.Var(bounds=(0.5, 20), initialize=3.0)                       #: Radius with bounds and a **starting guess**. Nonlinear solvers need a starting point.
m.h = pyo.Var(bounds=(0.5, 50), initialize=10.0)                      #: Height, also bounded and initialized.
                                                                      
m.area = pyo.Objective(expr=2 * math.pi * m.r**2 + 2 * math.pi * m.r * m.h)  #: `**` is power. r² and r·h make this objective **nonlinear**.
m.volume = pyo.Constraint(expr=math.pi * m.r**2 * m.h == V)           #: A nonlinear equality: the volume must be exactly 500.
                                                                      
result = pyo.SolverFactory("ipopt").solve(m)                          #: **Ipopt** is a free interior-point solver for smooth nonlinear problems.
print("Status:", result.solver.termination_condition)                 #: Ipopt reports `optimal` for a *local* optimum.
print(f"r = {pyo.value(m.r):.4f} cm,  h = {pyo.value(m.h):.4f} cm")   #: Optimal dimensions.
print(f"area = {pyo.value(m.area):.2f} cm²")                          #: Minimum metal area.
                                                                      
r_exact = (V / (2 * math.pi)) ** (1 / 3)                              #: Calculus gives r* = (V / 2π)^(1/3) and h* = 2r*.
print(f"calculus check: r* = {r_exact:.4f},  h* = {2 * r_exact:.4f}") #: Compare the solver with the textbook answer.
```

## Understanding the result
Ipopt finds **r ≈ 4.30 cm and h ≈ 8.60 cm**: the optimal can is exactly as tall as it is wide (h = 2r), which matches calculus. Three new ideas:

1. **Linear vs nonlinear.** Products of variables (r·h) or powers (r²) make a model nonlinear, so LP/MILP solvers like HiGHS cannot take it. Use Ipopt (continuous), Bonmin/Couenne (with integers) or commercial solvers.
2. **Initialization matters.** Nonlinear solvers walk downhill from the starting point.
3. **Local vs global.** Ipopt guarantees a *local* optimum. This problem is convex in practice, so it is also global. In general, try several starting points or use a global solver such as Couenne.

## Try it yourself
- Make the top and bottom twice as expensive as the side: objective 2·(2πr²) + 2πrh. How does the shape change?
- Remove `initialize=` and start from r = 0.5. Does Ipopt still converge?

@@@ e08
title: Staff Shift Scheduling: Integer Variables and Wrap-Around Indexing
concepts: RangeSet, NonNegativeIntegers, Param indexed by RangeSet, modular indexing
summary: Cover a 24-hour demand profile with 8-hour shifts using the fewest staff.
@@@
## Problem
A hospital pharmacy divides the day into six 4-hour periods. Staff work **8-hour shifts** (two consecutive periods) and may start at the beginning of any period. Shifts wrap around midnight, so a shift starting in period 6 continues into period 1. The minimum staff needed in each period:

| Period | 1 (00–04) | 2 (04–08) | 3 (08–12) | 4 (12–16) | 5 (16–20) | 6 (20–24) |
|---|---|---|---|---|---|---|
| Staff needed | 4 | 8 | 10 | 7 | 12 | 4 |

How many staff should start in each period to minimize the total head count?

## Mathematical model
```model
x[t] ∈ ℤ₊  = number of staff starting at period t
minimize     Σ_t x[t]
subject to   x[t] + x[t−1] ≥ need[t]     ∀ t    (period 0 means period 6)
```

## Code
```python
import pyomo.environ as pyo                                    #: Import Pyomo.
                                                               
need = {1: 4, 2: 8, 3: 10, 4: 7, 5: 12, 6: 4}                  #: Staff required in each period.
                                                               
m = pyo.ConcreteModel()                                        #: New model.
m.T = pyo.RangeSet(1, 6)                                       #: **RangeSet(1, 6)** is the ordered integer set {1, 2, 3, 4, 5, 6}.
m.need = pyo.Param(m.T, initialize=need)                       #: Requirement per period.
m.x = pyo.Var(m.T, within=pyo.NonNegativeIntegers)             #: Staff starting at each period: whole numbers only.
                                                               
m.headcount = pyo.Objective(expr=sum(m.x[t] for t in m.T))     #: Minimize total staff.
                                                               
def previous(t):                                               #: A tiny helper giving the period before t, wrapping 1 → 6.
    return 6 if t == 1 else t - 1                              #: Plain Python logic on *data* (not on variables) is fine inside rules.
                                                               
@m.Constraint(m.T)                                             #: One coverage constraint per period.
def cover(m, t):                                               
    return m.x[t] + m.x[previous(t)] >= m.need[t]              #: People on duty in t = those who started in t plus those who started in t−1.
                                                               
pyo.SolverFactory("highs").solve(m)                            #: Solve the integer program.
                                                               
print("Total staff:", int(pyo.value(m.headcount)))            #: Minimum head count.
for t in m.T:                                                  #: Show starts and coverage per period.
    on_duty = pyo.value(m.x[t] + m.x[previous(t)])             #: `value()` also evaluates whole expressions, not just variables.
    print(f"  period {t}: start {int(pyo.value(m.x[t])):2d}, on duty {on_duty:4.0f}, need {need[t]}")
```

## Understanding the result
The minimum head count is **26**. Some periods are over-covered (that is unavoidable when shifts overlap). Note the difference between logic on **data** (the `if t == 1` inside `previous`, fine) and logic on **variables**. You can never write `if m.x[t] > 3:` inside a model, because the value of x is unknown while the model is built. Logic on variables needs binary variables or GDP (Chapters 13 and 15).

## Try it yourself
- Change to 12-hour shifts (three consecutive periods).
- Give night starts (periods 5–6) a cost of 1.5 and others 1.0, then minimize total cost.

@@@ e09
title: Production and Inventory over Time: Linking Periods
concepts: ordered Set, first(), prev(), multi-period balance, Expression
summary: Plan four months of production with changing costs and inventory holding costs.
@@@
## Problem
A factory must meet monthly demand for a product over four months. It can produce up to **400 units per month**; production cost changes each month; leftover units can be stored for **$2 per unit per month**. Starting inventory is **50 units**. No backorders.

| Month | Jan | Feb | Mar | Apr |
|---|---|---|---|---|
| Demand | 300 | 350 | 450 | 500 |
| Cost per unit ($) | 10 | 11 | 13 | 14 |

## Mathematical model
```model
minimize     Σ_t ( cost[t]·P[t] + 2·I[t] )
subject to   I[t] = I[t−1] + P[t] − D[t]      ∀ t   (I[Jan−1] = 50)
             0 ≤ P[t] ≤ 400,   I[t] ≥ 0
```

## Code
```python
import pyomo.environ as pyo                                       #: Import Pyomo.
                                                                  
months = ["Jan", "Feb", "Mar", "Apr"]                             #: Time periods, in order.
demand = dict(zip(months, [300, 350, 450, 500]))                  #: zip pairs months with values → {"Jan": 300, ...}.
unit_cost = dict(zip(months, [10, 11, 13, 14]))                   #: Production cost per month.
HOLD, CAP, I0 = 2, 400, 50                                        #: Holding cost, capacity and initial inventory.
                                                                  
m = pyo.ConcreteModel()                                           #: New model.
m.T = pyo.Set(initialize=months, ordered=True)                    #: An **ordered** set remembers the sequence, so we can ask for first/previous.
m.P = pyo.Var(m.T, bounds=(0, CAP))                               #: Production each month, capped at 400.
m.I = pyo.Var(m.T, within=pyo.NonNegativeReals)                   #: End-of-month inventory (≥ 0 means no backorders).
                                                                  
m.month_cost = pyo.Expression(m.T, rule=lambda m, t: unit_cost[t] * m.P[t] + HOLD * m.I[t])  #: A named **Expression**: a reusable piece of algebra (not a variable).
m.total = pyo.Objective(expr=sum(m.month_cost[t] for t in m.T))   #: The objective just sums the named expressions.
                                                                  
@m.Constraint(m.T)                                                #: Inventory balance for every month.
def balance(m, t):                                                
    if t == m.T.first():                                          #: `m.T.first()` returns "Jan". Branching on the *index* is allowed.
        prev_inv = I0                                             #: Before January we have the given starting stock.
    else:                                                         
        prev_inv = m.I[m.T.prev(t)]                               #: `m.T.prev(t)` returns the previous month, e.g. prev("Mar") = "Feb".
    return m.I[t] == prev_inv + m.P[t] - demand[t]                #: Stock now = stock before + produced − sold.
                                                                  
pyo.SolverFactory("highs").solve(m)                               #: Solve.
                                                                  
print(f"Total cost: ${pyo.value(m.total):,.0f}")                  #: Optimal cost.
print("Month  Produce  Inventory  Cost")                          #: Table header.
for t in m.T:                                                     #: One row per month.
    print(f"{t:5s} {pyo.value(m.P[t]):8.0f} {pyo.value(m.I[t]):10.0f} {pyo.value(m.month_cost[t]):8.0f}")
```

## Understanding the result
Demand in March and April (950) exceeds what those two months can produce (800). The model **builds inventory early**, when production is cheaper, and carries it forward. That pays off only while the holding cost ($2/month) is smaller than the price increase. This "balance equation linking t and t−1" is the backbone of supply-chain, energy-storage and finance models.

## Try it yourself
- Raise the holding cost to $5. Does pre-building still pay?
- Allow backorders at $20/unit/month: split inventory into `I_plus` and `I_minus` variables.

@@@ e10
title: Shadow Prices: What Is One More Hour Worth?
concepts: Suffix, dual, rc (reduced cost), slack(), sensitivity analysis, mutable Param
summary: Read dual values to learn which resource is the bottleneck and how much it is worth.
@@@
## Problem
A bakery makes bread, cakes and cookies (profit per batch $8, $14, $10) using flour, sugar and oven time.

| Resource | Bread | Cake | Cookies | Available |
|---|---|---|---|---|
| Flour (kg) | 5 | 3 | 2 | 120 |
| Sugar (kg) | 0.5 | 3 | 2 | 60 |
| Oven (h) | 1 | 2 | 1.5 | 40 |

After finding the best plan, answer: **which resource is worth buying more of, and how much would you pay for one more unit?**

## Mathematical model
```model
maximize     8b + 14c + 10k
subject to   5b +   3c +   2k ≤ 120     (flour)     ← dual value = shadow price of flour
           0.5b +   3c +   2k ≤  60     (sugar)
             1b +   2c + 1.5k ≤  40     (oven)
             b, c, k ≥ 0
```

## Code
```python
import pyomo.environ as pyo                                        #: Import Pyomo.
                                                                   
profit = {"bread": 8, "cake": 14, "cookies": 10}                   #: Profit per batch.
use = {"flour": {"bread": 5, "cake": 3, "cookies": 2},             #: Resource use per batch, nested dict resource → product → amount.
       "sugar": {"bread": 0.5, "cake": 3, "cookies": 2},
       "oven":  {"bread": 1, "cake": 2, "cookies": 1.5}}
avail = {"flour": 120, "sugar": 60, "oven": 40}                    #: Resource availability.
                                                                   
m = pyo.ConcreteModel()                                            #: New model.
m.P = pyo.Set(initialize=profit.keys())                            #: Products.
m.R = pyo.Set(initialize=avail.keys())                             #: Resources.
m.avail = pyo.Param(m.R, initialize=avail, mutable=True)           #: **mutable=True** lets us change the value later without rebuilding the model.
m.make = pyo.Var(m.P, within=pyo.NonNegativeReals)                 #: Batches of each product.
m.profit = pyo.Objective(expr=sum(profit[p] * m.make[p] for p in m.P), sense=pyo.maximize)  #: Total profit.
m.res = pyo.Constraint(m.R, rule=lambda m, r: sum(use[r][p] * m.make[p] for p in m.P) <= m.avail[r])  #: One capacity constraint per resource.
                                                                   
m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)                   #: A **Suffix** named `dual` asks the solver to send back constraint dual values (shadow prices).
m.rc = pyo.Suffix(direction=pyo.Suffix.IMPORT)                     #: A Suffix named `rc` imports **reduced costs** of variables.
                                                                   
solver = pyo.SolverFactory("highs")                                #: Keep the solver object so we can reuse it.
solver.solve(m)                                                    #: First solve.
print(f"Profit = ${pyo.value(m.profit):.2f}")                      #: Optimal profit.
for p in m.P:                                                      #: Production plan with reduced costs.
    print(f"  {p:8s} batches = {pyo.value(m.make[p]):6.2f}   reduced cost = {round(m.rc[m.make[p]], 6) + 0.0:6.2f}")  #: Read a suffix value with `m.rc[variable]`.
for r in m.R:                                                      #: For each resource, report dual and slack.
    print(f"  {r:6s} shadow price = {m.dual[m.res[r]]:5.2f}   unused = {m.res[r].uslack():6.2f}")  #: `m.dual[constraint]` = extra profit per extra unit; `uslack()` = upper bound minus body.
                                                                   
m.avail["oven"] = 41                                               #: Sensitivity test: one more oven hour (possible because the Param is mutable).
solver.solve(m)                                                    #: Re-solve the same model object.
print(f"With 41 oven hours, profit = ${pyo.value(m.profit):.2f}")  #: The increase should equal the oven's shadow price.
```

## Understanding the result
Every constraint of a solved LP has a **dual value** (shadow price): how much the objective improves if its right-hand side grows by one unit, as long as the solution's basis does not change. Here the extra oven hour raises profit by exactly the oven's shadow price, which confirms the meaning. A resource with **zero** shadow price has slack: buying more of it is worthless. **Reduced costs** tell you how much a product's profit would have to rise before it becomes worth producing.

These numbers are central to research papers ("the marginal value of capacity is …"). Remember that duals exist for **LPs**. For MILPs, fix the integers and re-solve the LP to obtain them.

## Try it yourself
- Predict, then check, the profit with 121 kg of flour.
- Loop over oven hours 30, 35, …, 60 and print profit to see the shadow price change in steps.
