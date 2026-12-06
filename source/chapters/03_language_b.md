id: ch09
kind: chapter
part: II
num: 9
title: Objectives
lede: What the solver optimizes: single objectives, switching between several, and the two standard ways to handle multiple goals.
---
### `pyo.Objective` {#syn-objective}
**What it does:** declares the function to minimize or maximize.

```python
model.obj = pyo.Objective(expr=..., sense=pyo.minimize)      # or rule=f
```

| Argument | Meaning |
|---|---|
| `expr` | the expression to optimize |
| `rule` | alternatively, a function `(m) -> expression` |
| `sense` | `pyo.minimize` (default) or `pyo.maximize` |

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.x = pyo.Var(bounds=(0, 4)); m.y = pyo.Var(bounds=(0, 3))
m.profit = pyo.Objective(expr=5 * m.x + 4 * m.y, sense=pyo.maximize)
m.c = pyo.Constraint(expr=m.x + m.y <= 5)
pyo.SolverFactory("highs").solve(m)
print(pyo.value(m.profit), m.profit.sense == pyo.maximize)
```

!!! warning "Common mistake"
    A model must have **exactly one active objective** when solved. Two active objectives raise an error. If you declare several, deactivate all but one (see below).

### Switching objectives {#syn-multiple-objectives}
Declare several objectives and activate the one you want for each solve:

```python
model.cost = pyo.Objective(expr=..., sense=pyo.minimize)
model.co2  = pyo.Objective(expr=..., sense=pyo.minimize)
model.co2.deactivate()
solver.solve(model)                  # minimizes cost
model.cost.deactivate(); model.co2.activate()
solver.solve(model)                  # minimizes CO2
```

`pyo.ObjectiveList()` collects objectives added with `.add(expr, sense=...)`, which is handy when generating them in a loop.

### Weighted-sum and ε-constraint methods {#syn-multiobjective}
**Weighted sum:** combine objectives with weights, using a mutable Param so you can sweep it.

```python
model.w = pyo.Param(initialize=0.5, mutable=True)
model.obj = pyo.Objective(expr=model.w * f_cost + (1 - model.w) * f_co2)
```

**ε-constraint:** optimize one objective and bound the other. This finds Pareto points the weighted sum cannot reach on nonconvex fronts.

```python
model.eps = pyo.Param(initialize=1000, mutable=True)
model.co2_cap = pyo.Constraint(expr=f_co2 <= model.eps)
model.obj = pyo.Objective(expr=f_cost)
for e in eps_values:
    model.eps = e
    solver.solve(model); front.append((pyo.value(f_cost), pyo.value(f_co2)))
```

Example M02 builds a Markowitz efficient frontier with this exact pattern.

===
id: ch10
kind: chapter
part: II
num: 10
title: Constraints
lede: Every way to write a constraint (equality, inequality, ranged, indexed, skipped or listed), plus how to inspect its body, bounds and slack.
---
### `pyo.Constraint` {#syn-constraint}
**What it does:** declares a rule every solution must satisfy.

```python
model.c = pyo.Constraint(expr=lhs <= rhs)                  # single constraint
model.c = pyo.Constraint(model.I, rule=f)                  # one per i: f(m, i) -> relation
```

Relations can be `<=`, `>=`, `==`, or ranged `(lower, expr, upper)`.

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.I = pyo.Set(initialize=["a", "b"])
m.x = pyo.Var(m.I, within=pyo.NonNegativeReals)
m.total = pyo.Constraint(expr=sum(m.x[i] for i in m.I) == 10)
m.cap = pyo.Constraint(m.I, rule=lambda m, i: m.x[i] <= 7)
m.band = pyo.Constraint(expr=(2, m.x["a"] - m.x["b"], 4))        # 2 ≤ x_a − x_b ≤ 4
m.obj = pyo.Objective(expr=m.x["a"])
pyo.SolverFactory("highs").solve(m)
print({i: pyo.value(m.x[i]) for i in m.I})
```

### Decorator syntax {#syn-decorator}
**What it does:** `@model.Constraint(index_sets)` creates a constraint named after the decorated function. Same for `@model.Objective()`, `@model.Expression(...)`, `@model.Block(...)`, `@model.Disjunct(...)`, `@model.Disjunction(...)`.

```python
@model.Constraint(model.S)
def meet_demand(m, s):
    return sum(m.x[w, s] for w in m.W) >= m.demand[s]
```

### `pyo.Constraint.Skip` {#syn-skip}
**What it does:** returned from a rule, it tells Pyomo **not to create** the constraint for that index. Use it for boundary cases (first period, i == j pairs, missing arcs).

```python
def rest_rule(m, n, d):
    if d == m.D.last():
        return pyo.Constraint.Skip
    return m.x[n, d, "N"] + m.x[n, m.D.next(d), "D"] <= 1
```

Related: `pyo.Constraint.Feasible` (always satisfied; nothing is created) and `pyo.Constraint.Infeasible` (marks the model infeasible).

!!! warning "Common mistake"
    A rule that returns a plain `True`/`False` (because no variables ended up in the expression) raises *"Constraint … has a trivial Boolean value"*. Return `Constraint.Skip` in those cases instead.

### `pyo.ConstraintList` {#syn-constraintlist}
**What it does:** a constraint container you fill with `.add(relation)` inside loops, indexed 1, 2, 3, …. It is ideal for irregular constraints and for **algorithms that add cuts** (Benders in H10, subtour cuts in H01, GDP precedence in H05).

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.x = pyo.Var(range(3), bounds=(0, 5))
m.cuts = pyo.ConstraintList()
for k in range(3):
    m.cuts.add(m.x[k] + k <= 4)
print(len(m.cuts), m.cuts[2].expr)
```

### Constraint attributes and slack {#syn-constraint-attributes}

| Attribute / method | Meaning |
|---|---|
| `c.body` | the expression in the middle (variables moved to one side) |
| `c.lower`, `c.upper` | bounds (`None` if absent); `c.has_lb()`, `c.has_ub()` |
| `c.equality` | `True` for `==` constraints |
| `pyo.value(c.body)` | evaluate at the current solution |
| `c.slack()` | min(body − lower, upper − body): distance to the nearest bound |
| `c.lslack()`, `c.uslack()` | body − lower, upper − body |
| `c.expr` | the full relation, printable |
| `c.activate()`, `c.deactivate()` | switch on / off |

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.x = pyo.Var(bounds=(0, None))
m.c = pyo.Constraint(expr=2 * m.x <= 10)
m.o = pyo.Objective(expr=m.x, sense=pyo.maximize)
m.x.value = 3
print(pyo.value(m.c.body), m.c.upper, m.c.uslack())
```

### Writing constraints well {#syn-constraint-style}

- **Keep data on the right, variables on the left** when you can. Pyomo moves terms automatically, but readable constraints are easier to debug.
- **Avoid dividing by variables.** Write `x ≥ 0.2·y` instead of `x / y ≥ 0.2` (E06).
- **Bound everything you can.** Bounds help every solver and are required for big-M and GDP transformations.
- **Name constraints meaningfully** (`capacity`, `balance`, `meet_demand`). Names appear in error messages, duals and infeasibility reports.

===
id: ch11
kind: chapter
part: II
num: 11
title: Solvers and Solving
lede: Choosing a solver, calling it, passing options, and interpreting the results object, including termination conditions you must check.
---
### `pyo.SolverFactory` {#syn-solverfactory}
**What it does:** creates a solver interface by name.

```python
solver = pyo.SolverFactory("highs")
solver.available()            # True if Pyomo can find it (exception_flag=False to avoid errors)
```

| Name | Problem types | Free? | Notes |
|---|---|---|---|
| `"highs"` / `"appsi_highs"` | LP, MILP, convex QP | yes | `pip install highspy`; `appsi_` is the fast persistent interface |
| `"cbc"` | LP, MILP | yes | COIN-OR; executable |
| `"glpk"` | LP, MILP | yes | `glpsol` executable; slower on hard MILPs |
| `"ipopt"` | NLP (continuous) | yes | local optima; interior point |
| `"bonmin"` | MINLP (convex) | yes | heuristic on nonconvex problems |
| `"couenne"` | MINLP / NLP, global | yes | spatial branch-and-bound |
| `"scip"` | MILP, MINLP, global | yes | very capable open-source solver |
| `"gurobi"`, `"gurobi_direct"`, `"gurobi_persistent"` | LP, MILP, QP, MIQP, nonconvex QCP | academic | fast commercial |
| `"cplex"`, `"xpress"`, `"mosek"`, `"baron"` | various | academic | commercial |
| `"gdpopt"`, `"mindtpy"` | GDP, MINLP | yes | decomposition algorithms in Pyomo |

### `solver.solve()` {#syn-solve}
**What it does:** sends the model to the solver, waits, loads the solution into the variables and returns a **results** object.

```python
results = solver.solve(model, tee=False, load_solutions=True, options=None, timelimit=None)
```

| Argument | Meaning |
|---|---|
| `tee=True` | stream the solver's log to the screen (see progress, gaps, iterations) |
| `load_solutions` | load values into variables (set `False` to inspect status first) |
| `options` | dict of solver options for this call only |
| `symbolic_solver_labels=True` | use your component names in solver files (helpful for debugging) |

### Solver options {#syn-solver-options}
Options are passed through `solver.options[...]` (persistent for this solver object) or `solve(..., options={...})`. **Option names depend on the solver:**

| Goal | HiGHS | CBC | Ipopt | Gurobi |
|---|---|---|---|---|
| time limit (s) | `time_limit` | `sec` | `max_cpu_time` | `TimeLimit` |
| relative MIP gap | `mip_rel_gap` | `ratio` | – | `MIPGap` |
| threads | `threads` | `threads` | – | `Threads` |
| iteration limit | `simplex_iteration_limit` | – | `max_iter` | `IterationLimit` |
| tolerance | `primal_feasibility_tolerance` | – | `tol` | `FeasibilityTol` |

```python
solver = pyo.SolverFactory("highs")
solver.options["time_limit"] = 300
solver.options["mip_rel_gap"] = 0.01      # stop at 1% gap
results = solver.solve(model, tee=True)
```

### The results object and termination conditions {#syn-results}
**What it does:** reports what happened. The two key fields are:

```python
results.solver.status                 # ok, warning, error, aborted
results.solver.termination_condition  # why the solver stopped
```

| `TerminationCondition` | Meaning | What to do |
|---|---|---|
| `optimal` | proven optimal (globally for LP/MILP, locally for Ipopt) | use the solution |
| `locallyOptimal` | local optimum (some NLP interfaces) | consider multi-start or a global solver |
| `feasible` | a feasible solution, optimality not proven | check the gap |
| `maxTimeLimit` | stopped by the time limit | check whether a solution was loaded and its gap |
| `maxIterations` | iteration limit reached | raise the limit, improve scaling or initial values |
| `infeasible` | no feasible solution exists | debug with Chapter 16 / Appendix C |
| `unbounded` | objective improves forever | a constraint or bound is missing |
| `infeasibleOrUnbounded` | solver could not tell which | add bounds, or solve with presolve off to tell |
| `other`, `error` | something else went wrong | read the log with `tee=True` |

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.x = pyo.Var(bounds=(0, 1))
m.c = pyo.Constraint(expr=m.x >= 2)              # impossible
m.o = pyo.Objective(expr=m.x)
res = pyo.SolverFactory("highs").solve(m, load_solutions=False)
print(res.solver.termination_condition)
print(res.solver.termination_condition == pyo.TerminationCondition.infeasible)
```

### `assert_optimal_termination` and `check_optimal_termination` {#syn-assert-optimal}
**What they do:** `pyo.check_optimal_termination(results)` returns `True`/`False`. `pyo.assert_optimal_termination(results)` raises an error unless the solve was optimal. Use them in scripts and experiment loops so failures never pass silently (R10).

```python
results = solver.solve(model)
if not pyo.check_optimal_termination(results):
    print("Warning:", results.solver.termination_condition)
```

!!! warning "Common mistake"
    Printing `pyo.value(model.x)` without checking the termination condition. After an infeasible or failed solve, variables may hold stale or meaningless values. In research code, **always check before you record results.**

### Persistent and APPSI solvers {#syn-persistent}
**What they do:** keep the model loaded inside the solver between solves, so only changes are sent. They are much faster for loops of many small re-solves (R03 performs 2,000 solves this way).

```python
opt = pyo.SolverFactory("appsi_highs")        # updates mutable Params automatically
for k in range(1000):
    model.c[i] = new_cost
    opt.solve(model)
```

The classic persistent interfaces (`"gurobi_persistent"`, `"cplex_persistent"`) need an explicit `opt.set_instance(model)` and calls such as `opt.add_constraint(c)` when you change the model.

### Writing model files {#syn-write}
**What it does:** exports the model in a standard format to inspect it, send it to a colleague, or run it on another machine or NEOS.

```python
model.write("model.lp", io_options={"symbolic_solver_labels": True})   # CPLEX LP format (readable)
model.write("model.nl")                                                 # AMPL NL (nonlinear)
model.write("model.mps")                                                # MPS
model.write("model.gms")                                                # GAMS
```

Opening the `.lp` file of a small instance is one of the best ways to verify that constraints are what you intended.

===
id: ch12
kind: chapter
part: II
num: 12
title: Reading Results, Duals and Suffixes
lede: Getting numbers out of a solved model: values, tables, duals and reduced costs, and exporting results for analysis.
---
### Reading values {#syn-reading-values}
After a successful solve:

```python
pyo.value(m.x["a"])                                   # one variable
{i: pyo.value(m.x[i]) for i in m.I}                   # dict over an index
[i for i in m.I if pyo.value(m.y[i]) > 0.5]           # selected binaries
m.x.extract_values()                                  # dict {index: value} for the whole Var
pyo.value(m.obj)                                      # objective
```

!!! tip "Tip"
    Compare binaries with `> 0.5` and print continuous values with rounding. Solvers return numbers like `0.9999999` or `-1e-12` because of floating-point tolerances (E04, M04).

### Results to pandas {#syn-to-pandas}
**What it does:** turns solutions into tables for analysis, plots and CSV files.

```python show
import pandas as pd
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.W = pyo.Set(initialize=["W1", "W2"]); m.S = pyo.Set(initialize=["S1", "S2", "S3"])
m.x = pyo.Var(m.W, m.S, initialize=lambda m, w, s: 10 * int(w[1]) + int(s[1]))   # pretend solution values
s = pd.Series(m.x.extract_values())                    # MultiIndex series
print(s.unstack())                                     # warehouse × store table
```

Save with `df.to_csv("results/run01.csv")`. Store the solver status, objective, gap and time alongside the decision values for every experiment.

### `pyo.Suffix` {#syn-suffix}
**What it does:** attaches extra information to components. It is used to **import** solver information (duals, reduced costs), **export** information to solvers (priorities, warm starts) or hold **local** metadata (labels for parmest, R05).

```python
model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)      # constraint duals (shadow prices)
model.rc   = pyo.Suffix(direction=pyo.Suffix.IMPORT)      # variable reduced costs
model.tags = pyo.Suffix(direction=pyo.Suffix.LOCAL)       # your own metadata
```

The suffix **name** matters: solvers fill suffixes called `dual`, `rc`, `slack`, `urc`, `lrc` and others they recognise. Declare suffixes **before** solving.

### Dual values and reduced costs {#syn-duals}
**What it does:** after solving an LP with a `dual` suffix, `model.dual[con]` is the constraint's shadow price: the change in the optimal objective per unit increase of its right-hand side. `model.rc[var]` is the variable's reduced cost.

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.x = pyo.Var(within=pyo.NonNegativeReals); m.y = pyo.Var(within=pyo.NonNegativeReals)
m.o = pyo.Objective(expr=3 * m.x + 4 * m.y, sense=pyo.maximize)
m.c1 = pyo.Constraint(expr=m.x + 2 * m.y <= 14)
m.c2 = pyo.Constraint(expr=3 * m.x - m.y >= 0)
m.c3 = pyo.Constraint(expr=m.x - m.y <= 2)
m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
pyo.SolverFactory("highs").solve(m)
for c in [m.c1, m.c2, m.c3]:
    print(c.name, round(m.dual[c], 3))
```

Sign convention: for a **maximization**, a binding `≤` constraint has a positive dual (more resource → more profit). For **minimization**, a binding `≤` constraint has a dual ≤ 0. In general, dual = ∂(optimal objective)/∂(right-hand side).

!!! research "Research note"
    Duals are defined for LPs (and convex continuous problems). For a MILP, solve, fix all integer variables (`TransformationFactory("core.fix_discrete")`), re-solve the LP and then read duals. They are the duals *given* the integer decisions, which is how papers usually report marginal values.

### Saving and reloading solutions {#syn-save-results}
For long runs, save solution values so you can analyse them later without re-solving:

```python
import json
sol = {v.name: pyo.value(v) for v in m.component_data_objects(pyo.Var)}
json.dump(sol, open("results/solution.json", "w"))
# later: load and assign back as initial values (a warm start)
for v in m.component_data_objects(pyo.Var):
    if v.name in sol: v.set_value(sol[v.name])
```

===
id: ch13
kind: chapter
part: II
num: 13
title: Getting Data into Models
lede: From dictionaries, pandas DataFrames, CSV and Excel files into Pyomo, plus the AbstractModel and DataPortal route.
---
### Dictionaries: the universal format {#syn-dict-data}
Pyomo's `initialize=` accepts dictionaries everywhere:

| Component | Dict shape |
|---|---|
| Set | a list, or dict keys |
| 1-D Param | `{i: value}` |
| 2-D Param | `{(i, j): value}`: **tuple keys** |
| Indexed Set | `{i: [members]}` |

Everything else (CSV, Excel, databases, JSON) is converted to these shapes first.

### From pandas DataFrames {#syn-pandas-data}
Two idioms cover almost every case (Example M10):

```python show
import pandas as pd
import pyomo.environ as pyo
df = pd.DataFrame({"plant": ["P1", "P1", "P2"], "dc": ["D1", "D2", "D1"], "cost": [2.0, 3.5, 3.0]})
cap = pd.DataFrame({"plant": ["P1", "P2"], "cap": [900, 700]})
m = pyo.ConcreteModel()
m.P = pyo.Set(initialize=cap["plant"])
m.cap = pyo.Param(m.P, initialize=cap.set_index("plant")["cap"].to_dict())              # 1-D
m.L = pyo.Set(initialize=list(df[["plant", "dc"]].itertuples(index=False, name=None)), dimen=2)   # sparse 2-D set
m.cost = pyo.Param(m.L, initialize=df.set_index(["plant", "dc"])["cost"].to_dict())     # 2-D
print(m.cap["P2"], list(m.L), m.cost["P1", "D2"])
```

Reading files is then one line: `df = pd.read_csv("lanes.csv")` or `pd.read_excel("data.xlsx", sheet_name="lanes")`.

### From NumPy arrays {#syn-numpy-data}
Index with integer RangeSets that match the array's 0-based positions, and convert NumPy scalars with `float()`/`int()` when building expressions or Params:

```python
m.I = pyo.RangeSet(0, n - 1)
m.cost = pyo.Param(m.I, m.I, initialize={(i, j): float(C[i, j]) for i in range(n) for j in range(n)})
```

### AbstractModel with a `.dat` file {#syn-dat-file}
**What it does:** separates model and data completely. The data file uses AMPL-like syntax:

```text
# diet.dat
set F := oats milk eggs ;
param cost := oats 0.30  milk 0.25  eggs 0.40 ;
param kcal := oats 150   milk 120   eggs 155 ;
```

```python
model = pyo.AbstractModel()
model.F = pyo.Set()
model.cost = pyo.Param(model.F)
model.kcal = pyo.Param(model.F)
model.x = pyo.Var(model.F, within=pyo.NonNegativeReals)
model.obj = pyo.Objective(rule=lambda m: sum(m.cost[f] * m.x[f] for f in m.F))
model.energy = pyo.Constraint(rule=lambda m: sum(m.kcal[f] * m.x[f] for f in m.F) >= 2000)
instance = model.create_instance("diet.dat")       # a concrete instance
pyo.SolverFactory("highs").solve(instance)
```

In an AbstractModel, objectives and constraints **must** use rules (`rule=`), because no data exists when they are declared.

### Data dictionaries for `create_instance` {#syn-data-dict}
**What it does:** supplies AbstractModel data from Python without files. Note the outer `{None: ...}` level, which stands for the top-level model's namespace:

```python show
import pyomo.environ as pyo
model = pyo.AbstractModel()
model.F = pyo.Set()
model.cost = pyo.Param(model.F)
data = {None: {"F": {None: ["oats", "milk"]}, "cost": {"oats": 0.3, "milk": 0.25}}}
inst = model.create_instance(data)
print(list(inst.F), inst.cost["milk"])
```

### `DataPortal` {#syn-dataportal}
**What it does:** loads AbstractModel data from CSV, Excel, JSON, YAML or databases into a container that `create_instance` accepts.

```python
data = pyo.DataPortal()
data.load(filename="foods.csv", select=("food", "cost"), param=model.cost, index=model.F)
instance = model.create_instance(data)
```

For ConcreteModels, pandas is usually simpler and more flexible.
