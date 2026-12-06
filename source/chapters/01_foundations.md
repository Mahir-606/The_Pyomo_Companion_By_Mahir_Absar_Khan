id: ch01
kind: chapter
part: I
num: 1
title: Optimization in Plain Language
lede: The vocabulary of optimization (variables, objectives, constraints, feasibility, optimality, relaxations and duals) explained without heavy mathematics.
---
## What is an optimization problem?
An **optimization problem** asks for the *best* choice among all *allowed* choices. Every optimization problem, from a homework exercise to a national power-grid model, has the same three ingredients:

| Ingredient | Question it answers | Example (furniture workshop) |
|---|---|---|
| **Decision variables** | What can we choose? | number of tables *x* and chairs *y* to make |
| **Objective function** | What do we want to make as large or as small as possible? | profit 70*x* + 50*y* (maximize) |
| **Constraints** | What rules must every choice obey? | carpentry hours 4*x* + 3*y* ≤ 240, painting hours 2*x* + *y* ≤ 100, *x*, *y* ≥ 0 |

A fourth ingredient appears in every real model even though the optimizer does not decide it: **parameters** (the data). Parameters are fixed numbers that describe the situation, such as the profit of 70 per table or the 240 available carpentry hours.

**Modeling** is the art of translating a real situation into these ingredients. **Solving** is the job of a solver, a program that searches mathematically for the best values of the decision variables.

!!! tip "The single most useful habit"
    Before writing any code, write the model on paper in four labeled blocks: *Sets & parameters*, *Variables*, *Objective*, *Constraints*. Pyomo code mirrors exactly this structure, so once the paper model is right, the code follows almost mechanically.

## Feasible, optimal, infeasible, unbounded
A choice of values for all decision variables is a **solution** (even a bad one).

- A solution that satisfies all constraints is **feasible**. The set of all feasible solutions is the **feasible region**.
- A feasible solution with the best possible objective value is **optimal**. There may be several optimal solutions with the same value (**alternative optima**).
- If no solution satisfies all constraints, the problem is **infeasible**. This usually signals a modeling error or contradictory data.
- If the objective can improve forever (e.g., profit → ∞) the problem is **unbounded**. This almost always means a constraint is missing.

The picture below shows the furniture problem (Example E01). The shaded polygon is the feasible region; the dashed lines are **contours** of the objective (all points with the same profit). Moving the contour in the improving direction until it last touches the region gives the optimum, at the corner (30, 40).

[[fig:feasible]]

For a **linear** problem the optimum is always at a corner (**vertex**) of the feasible region, if an optimum exists. The famous **simplex method** walks from corner to corner, improving each time.

## Binding constraints and slack
At the optimum, a constraint is **binding** (or *active*) if it holds with equality: the resource is fully used. Otherwise it has **slack**, the unused amount. In the furniture example both constraints are binding: all 240 carpentry hours and all 100 painting hours are used. Knowing which constraints bind tells you where the real bottlenecks are.

## Families of optimization problems
Solvers specialise in particular problem families, so you must know which family your model belongs to.

| Family | Variables | Objective & constraints | Typical solver | Example in this book |
|---|---|---|---|---|
| **LP** (linear program) | continuous | all linear | HiGHS, CBC, Gurobi | E01, E02, E03 |
| **MILP** (mixed-integer linear) | some integer/binary | all linear | HiGHS, CBC, Gurobi, CPLEX | E04, M01, H01 |
| **QP** (quadratic program) | continuous | quadratic objective, linear constraints | Ipopt, Gurobi | M02 |
| **NLP** (nonlinear program) | continuous | any smooth functions | Ipopt | E07, H07 |
| **MINLP** (mixed-integer nonlinear) | some integer | nonlinear | Bonmin, Couenne, BARON, SCIP | H09, R09 |
| **GDP** (generalized disjunctive) | continuous + logical | disjunctions ("either–or") | reformulate to MILP/MINLP, or GDPopt | H05, R06 |
| **Stochastic program** | decisions before/after uncertainty | expectation over scenarios | extensive form + LP/MILP solver, mpi-sppy | H04, R04, R07 |
| **Dynamic optimization** | functions of time | differential equations | discretize with pyomo.dae, then Ipopt | H07 |

**Linear** means every term is a constant times a variable: 3*x*, −2.5*y*. Terms like *x*·*y*, *x*², √*x*, e^*x* or log *x* are **nonlinear**.

## Convex and nonconvex; local and global
A problem is **convex** if (for minimization) its feasible region has no "dents" and its objective is bowl-shaped. Convex problems have a crucial property: **any local optimum is a global optimum**. LPs are always convex.

A **local optimum** is better than all nearby solutions; a **global optimum** is better than all solutions anywhere. Nonlinear solvers such as Ipopt find local optima. For **nonconvex** problems (bilinear terms, concave costs, trigonometric functions) a local optimum may be far from the global one. You then need a **global solver** (Couenne, BARON, SCIP) or several starting points. Example H09 shows a case where a local solver gets stuck.

Integer variables also make a problem nonconvex (the feasible set is a collection of separate points). Yet MILP solvers still find *global* optima, thanks to branch-and-bound.

## How solvers work, in one page
You never need to implement these, but knowing the idea helps you read solver logs and choose good formulations.

- **Simplex method (LP):** moves along the edges of the feasible polytope from vertex to vertex. Very fast in practice, and gives dual values for free.
- **Interior-point methods (LP, QP, NLP):** walk through the *inside* of the feasible region along a central path. Ipopt is an interior-point method for nonlinear problems.
- **Branch-and-bound (MILP, MINLP):** first solves the **LP relaxation** (integer requirements dropped). If a variable that should be integer is fractional, say *x* = 2.4, it **branches** into two subproblems (*x* ≤ 2 and *x* ≥ 3) and repeats. The best integer solution found so far is the **incumbent** (an upper bound when minimizing). The best relaxation value still open gives a **lower bound**. When the two bounds meet, the incumbent is proven optimal.
- **Cutting planes:** extra inequalities that cut off fractional points without removing integer solutions, tightening the relaxation.
- **Spatial branch-and-bound (global NLP/MINLP):** like branch-and-bound, but it also splits ranges of continuous variables and uses convex **relaxations** of nonconvex terms.

The **optimality gap** reported by MILP solvers is

```model
gap = |incumbent − best bound| / |incumbent|
```

A gap of 0% means proven optimal. A run stopped at a time limit with a 2% gap means "this solution is at most 2% worse than the true optimum".

## Relaxations and why formulation matters
A **relaxation** removes or loosens some constraints, making the problem easier. Its optimal value is a **bound** on the original problem: no worse than the true optimum. The LP relaxation of a MILP drives branch-and-bound. Two correct formulations of the same problem can have very different relaxations: a **tighter** formulation (relaxation closer to the integer hull) usually solves much faster. This is why the book keeps talking about small big-M values (Example M04), valid inequalities (M01) and symmetry breaking (M07).

## Duality and shadow prices
Every LP has a twin problem, its **dual**. Each constraint of the original (**primal**) problem has a dual variable, also called its **shadow price**: the rate at which the optimal objective improves if the constraint's right-hand side is relaxed by one unit. Shadow prices answer economic questions such as "what is one more machine-hour worth?" (Example E10). Dual information also powers decomposition algorithms like Benders (Example H10) and robust counterparts (H08).

Duals are clean for LPs. For MILPs they are not directly defined; the usual research practice is to fix the integer variables at their optimal values and re-solve the remaining LP to obtain duals.

## Uncertainty and multiple objectives
Real data is uncertain. Common responses:

- **Stochastic programming:** represent uncertainty by **scenarios** with probabilities, and optimize expected performance. **First-stage** decisions are made now; **second-stage** (recourse) decisions adapt to each scenario (H04, R04, R07).
- **Robust optimization:** protect constraints against all values in an **uncertainty set**, often with a budget limiting how many parameters deviate (H08).
- **Sensitivity analysis:** re-solve with changed parameters to see how the answer moves (E10, M02, R08).

When there are several objectives (cost *and* emissions, return *and* risk), there is usually no single best solution, only a set of **Pareto-optimal** trade-offs. Two standard approaches: the **weighted sum** (optimize *w*₁*f*₁ + *w*₂*f*₂) and the **ε-constraint** method (optimize *f*₁ subject to *f*₂ ≤ ε, sweeping ε). Example M02 traces such a frontier.

## Where machine learning meets optimization
Research increasingly combines the two:

- **ML inside optimization:** trained models (neural networks, trees) embedded as constraints or objectives (R01, R02).
- **ML for the inputs:** predictions of costs or demands feeding an optimizer, possibly trained for decision quality (R03).
- **ML for scenarios:** generative models producing scenarios for stochastic programs (R07).
- **Optimization for ML:** training robust or sparse models by solving optimization problems (M06).
- **LLMs that write models:** translating natural-language problems into solver-ready code (R10).

Pyomo is a common bridge in all of these because it lives in Python, next to the ML libraries.

===
id: ch02
kind: chapter
part: I
num: 2
title: Setting Up Your Toolbox
lede: Install Python, Pyomo and free solvers; check that everything works; and know where commercial solvers fit in.
---
## The pieces
A working setup has three layers:

1. **Python**, version 3.9 or newer (this book used 3.13).
2. **Pyomo**, the modeling language: a Python package.
3. **Solvers**, separate programs that actually solve the models. Pyomo talks to them through files or Python APIs.

!!! warning "Common mistake"
    Installing Pyomo alone and expecting `solve()` to work. Pyomo ships **no solver**. You will get *"No executable found for solver …"* until you install one.

## Installing Pyomo and HiGHS (LP/MILP)
The quickest complete setup uses pip:

```bash
pip install pyomo highspy
```

`highspy` installs the HiGHS solver as a Python package, so it works on Windows, macOS and Linux without extra steps. In Pyomo it is used as `pyo.SolverFactory("highs")`.

If you use **Anaconda** or **Miniconda**, conda-forge provides Pyomo and several solvers:

```bash
conda install -c conda-forge pyomo highspy ipopt glpk
```

## Installing Ipopt, CBC, Bonmin and Couenne
For nonlinear and mixed-integer nonlinear models you need more solvers. Two convenient routes:

**Route 1 (conda-forge):** `conda install -c conda-forge ipopt coincbc` (Bonmin and Couenne are also on conda-forge for Linux/macOS).

**Route 2 (IDAES binaries, any OS with pip):** the IDAES project distributes pre-compiled solver binaries:

```bash
pip install idaes-pse
idaes get-extensions
```

This downloads Ipopt, CBC, CLP, Bonmin and Couenne into a folder under your home directory (e.g. `~/.idaes/bin`). Add that folder to your **PATH** environment variable so Pyomo can find the executables.

## Check that everything works
Run this short script. It prints which solvers Pyomo can find:

```python show
import pyomo
import pyomo.environ as pyo
print("Pyomo version:", pyomo.__version__)
for name in ["highs", "cbc", "glpk", "ipopt", "bonmin", "couenne", "gurobi"]:
    ok = pyo.SolverFactory(name).available(exception_flag=False)
    print(f"{name:8s} {'available' if ok else 'not found'}")
```

`available(exception_flag=False)` returns `True` or `False` instead of raising an error, which makes it ideal for checks like this.

## Commercial solvers
**Gurobi**, **CPLEX**, **Xpress**, **Mosek** and **BARON** are commercial solvers that are often much faster on hard instances. Most offer **free academic licenses**. After installing one, you only change the solver name: `pyo.SolverFactory("gurobi")`, `"cplex"`, `"xpress"`, `"mosek"`, `"baron"`. Your model code stays the same, which is one of Pyomo's biggest advantages.

!!! research "Research note"
    Papers must report the solver, its version and key settings (time limit, optimality gap, threads) together with the hardware. Reviewers increasingly expect it, and results are not reproducible without it.

## Where to write code
- **Jupyter notebooks** (`pip install notebook`) are excellent for learning and analysis: build the model in one cell, solve in another, plot in a third.
- **VS Code** or **PyCharm** are better for larger projects with several files, version control and debugging.

A sensible research layout:

```text
my_project/
├── data/            input CSV / Excel files
├── model.py         a function build_model(data) -> ConcreteModel
├── run.py           loads data, builds, solves, saves results
├── analysis.ipynb   tables and figures from saved results
└── results/         CSV / JSON outputs, one file per experiment
```

Keeping the model in a **function** that receives data and returns a model makes it easy to run many experiments, test small instances and reuse the model in decomposition algorithms.

===
id: ch03
kind: chapter
part: I
num: 3
title: The Anatomy of a Pyomo Model
lede: The five-step recipe every model follows, what "components" are, how indexing and rules work, and the difference between building and solving.
---
## The five-step recipe
Every Pyomo program, from Example E01 to the research examples, follows the same five steps:

[[fig:lifecycle]]

```python show
import pyomo.environ as pyo

model = pyo.ConcreteModel()                          # 1. create a model (a container)

model.x = pyo.Var(within=pyo.NonNegativeReals)       # 2. declare decision variables
model.y = pyo.Var(within=pyo.NonNegativeReals)

model.profit = pyo.Objective(expr=70*model.x + 50*model.y, sense=pyo.maximize)   # 3. objective

model.carpentry = pyo.Constraint(expr=4*model.x + 3*model.y <= 240)              # 4. constraints
model.painting  = pyo.Constraint(expr=2*model.x + model.y <= 100)

pyo.SolverFactory("highs").solve(model)              # 5. solve ...
print(pyo.value(model.x), pyo.value(model.y), pyo.value(model.profit))   # ... and read results
```

## Components: the building blocks
Everything you attach to a model (`Set`, `Param`, `Var`, `Objective`, `Constraint`, `Expression`, `Block`, `Suffix`) is a **component**. You attach a component by assigning it to an attribute of the model:

```python
model.x = pyo.Var()        # the component's name is "x"
```

The attribute name becomes the component's **name**, which Pyomo uses in printouts, error messages and files. You can retrieve components later through the same attribute (`model.x`) or by name (`model.component("x")`).

!!! warning "Common mistake"
    Assigning a second component to the same name (`model.c = ...` twice) raises an error or a warning, depending on the component type. Assigning a component to a plain Python variable (`x = pyo.Var()`) without attaching it to the model means the model never sees it.

## Concrete vs abstract models
Pyomo has two model types:

| | `ConcreteModel` | `AbstractModel` |
|---|---|---|
| When is data needed? | immediately, while building | later, when an *instance* is created |
| Typical data source | Python dicts, pandas, NumPy | `.dat` files, `DataPortal`, data dicts |
| Style | ordinary Python script | write the model once, load many data files |
| Used in this book | almost everywhere | Chapter 13 |

In research code, **ConcreteModel inside a function** (`def build_model(data): ...`) gives the same "write once, use with many datasets" benefit as an abstract model, with plain Python. That is why this book uses it almost everywhere.

## Indexed components
Real models have thousands of variables, which you declare in families indexed by **sets**:

```python
model.F = pyo.Set(initialize=["oats", "milk", "eggs"])
model.servings = pyo.Var(model.F, within=pyo.NonNegativeReals)   # one variable per food
model.servings["milk"]                                          # one element of the family
```

You can index by several sets (`pyo.Var(model.W, model.S)` creates one variable per warehouse–store pair) and use Python lists or ranges directly (`pyo.Var(range(10))`). Accessing an index that does not exist raises a `KeyError`.

## Rules: functions that build pieces of the model
For indexed constraints you write a **rule**: a Python function that receives the model plus one index value and returns one constraint expression. Pyomo calls it once per index:

```python
def nutrient_rule(m, n):                       # m = the model, n = one nutrient
    return sum(m.content[f, n] * m.servings[f] for f in m.F) >= m.min_req[n]
model.nutrition = pyo.Constraint(model.N, rule=nutrient_rule)
```

The same idea can be written three ways. Use whichever reads best:

```python
# (a) named function + rule=
model.c = pyo.Constraint(model.N, rule=nutrient_rule)

# (b) lambda for one-liners
model.c = pyo.Constraint(model.N, rule=lambda m, n: sum(...) >= m.min_req[n])

# (c) decorator: the function name becomes the component name
@model.Constraint(model.N)
def c(m, n):
    return sum(...) >= m.min_req[n]
```

!!! warning "Common mistake"
    Writing `rule=nutrient_rule()` with parentheses. That *calls* the function immediately with no arguments, which raises a `TypeError`. Pass the function itself: `rule=nutrient_rule`.

## Expressions are symbolic
When you write `70*model.x + 50*model.y`, Python does not compute a number. Pyomo builds an **expression tree** that the solver will later receive. That is why you can write algebra with variables before any values exist.

The flip side: **Python logic cannot inspect variable values while the model is being built.** These do *not* work inside a model:

```python
if model.x >= 5: ...            # error: the truth value of an expression is undefined
max(model.x, model.y)           # wrong: Python's max cannot compare expressions
math.exp(model.x)               # error: use pyo.exp(model.x) instead
np.sqrt(model.x)                # avoid: use pyo.sqrt(model.x)
```

To model "if", "max" or "either–or" relationships you use binary variables, auxiliary variables or GDP (Chapter 14). Using Python logic on **data** (parameters, indices) is perfectly fine: `if t == 1:` inside a rule is a common pattern.

## Build time vs solve time
A Pyomo program has two phases:

1. **Build time:** Python runs your code, rules are called, and the expression tree is created. Errors here are Python errors (`KeyError`, `TypeError`, …).
2. **Solve time:** Pyomo writes the model in a format the solver understands, the solver runs, and the solution is loaded back into the variables. Problems here are reported through the **results object** (infeasible, unbounded, time limit …).

After a successful solve, `pyo.value(model.x)` returns the number the solver found. Before solving, it returns the initial value (or `None`).

## Inspecting a model
Three methods you will use constantly:

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.I = pyo.Set(initialize=[1, 2])
m.x = pyo.Var(m.I, bounds=(0, 10))
m.c = pyo.Constraint(expr=m.x[1] + 2 * m.x[2] <= 8)
m.o = pyo.Objective(expr=m.x[1] + m.x[2], sense=pyo.maximize)
pyo.SolverFactory("highs").solve(m)
m.x.display()        # values of one component
m.c.pprint()         # full definition of a component
print(pyo.value(m.o))
```

- `model.pprint()` prints every component's definition: great for checking that the model is what you think it is.
- `model.display()` prints current values: great after solving.
- `pyo.value(expr)` evaluates any variable, parameter, expression, objective or constraint body to a number.
