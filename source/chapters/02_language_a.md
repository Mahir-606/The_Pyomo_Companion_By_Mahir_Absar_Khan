id: ch04
kind: chapter
part: II
num: 4
title: Models, Blocks and Components
lede: The containers that hold everything else: ConcreteModel, AbstractModel and Block, plus the methods every component shares.
---
## Overview
A **model** is a container of components. A **Block** is a container *inside* a model: a sub-model with its own variables and constraints. Models are themselves blocks, so everything in this chapter about blocks also applies to models.

### `pyo.ConcreteModel` {#syn-concretemodel}
**What it does:** creates a model whose components are built immediately, using data available now. This is the model type used in almost all research code.

```python
model = pyo.ConcreteModel(name="optional name")
```

| Argument | Meaning |
|---|---|
| `name` | optional label shown in printouts (default `"unknown"`) |

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel(name="Demo")
m.x = pyo.Var(initialize=2.0)
print(m.name, pyo.value(m.x))
```

!!! tip "Tip"
    Wrap model construction in a function, `def build_model(data): m = pyo.ConcreteModel(); ...; return m`. You can then create fresh models for each experiment, scenario or test.

### `pyo.AbstractModel` {#syn-abstractmodel}
**What it does:** declares a model *structure* without data. Components are constructed later by `create_instance(data)`, which returns a concrete instance. Useful when one model is run with many `.dat` data files. See Chapter 13 for a complete example.

```python
model = pyo.AbstractModel()
model.I = pyo.Set()
model.p = pyo.Param(model.I)
instance = model.create_instance("data.dat")      # or create_instance(data_dict)
```

### `pyo.Block` {#syn-block}
**What it does:** groups related components into a named sub-model. Indexed blocks create one sub-model per index: one per scenario (H04), per network layer (R01), per plant or per time period.

```python
model.b = pyo.Block()                              # single block
model.scen = pyo.Block(model.S, rule=build_scen)   # one block per s in S; rule(b, s) fills block b
```

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.S = pyo.Set(initialize=["low", "high"])
demand = {"low": 80, "high": 120}
def build(b, s):                                   # b is the new (empty) block for scenario s
    b.y = pyo.Var(bounds=(0, None))
    b.meet = pyo.Constraint(expr=b.y >= demand[s])
m.scen = pyo.Block(m.S, rule=build)
m.obj = pyo.Objective(expr=sum(m.scen[s].y for s in m.S))
pyo.SolverFactory("highs").solve(m)
print({s: pyo.value(m.scen[s].y) for s in m.S})
```

Inside a block rule, `b.model()` returns the top-level model (to reach shared variables) and `b.parent_block()` returns the block one level up.

### `model.clone()` {#syn-clone}
**What it does:** returns an independent deep copy of a model or block. Use it before applying transformations you want to compare (R06), or to keep an untouched original.

```python
m2 = m.clone()
pyo.TransformationFactory("gdp.hull").apply_to(m2)   # m is unchanged
```

### `add_component`, `del_component`, `component` {#syn-add-component}
**What they do:** add, delete or fetch components by **name string**, which is useful when names are generated programmatically (see R10, where `setattr`/`getattr` are used the same way).

```python
model.add_component("cap_" + site, pyo.Constraint(expr=...))   # same as setattr(model, "cap_"+site, ...)
model.del_component(model.old_con)                              # remove a component
c = model.component("cap_A")                                    # fetch by name (None if absent)
```

### Reserved names {#syn-reserved}
Blocks have methods such as `load`, `solve`, `name`, `model`, `clone`, `display`, `pprint`, `write`, `transfer_attributes_from`. **You cannot use these as component names.** Example H02 hit exactly this: naming a constraint `load` raises *"Attempting to declare a block component using the name of a reserved attribute"*. Pick another name (e.g., `load_flow`).

### `pprint()` and `display()` {#syn-pprint}
**What they do:** `pprint()` prints component *definitions* (sets, bounds, expressions). `display()` prints current *values*. Both work on a whole model, a block or a single component.

```python
model.pprint()            # everything
model.x.pprint()          # one component
model.display()           # values after solving
```

### Iterating over components {#syn-component-objects}
**What it does:** `component_objects(ctype)` yields each component (e.g. each indexed `Var` as a whole). `component_data_objects(ctype)` yields every individual element (each scalar variable `x[1]`, `x[2]`, …). Both search into sub-blocks by default.

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.x = pyo.Var([1, 2, 3], initialize=1.0)
m.y = pyo.Var(initialize=5.0)
print([v.name for v in m.component_objects(pyo.Var)])
print([v.name for v in m.component_data_objects(pyo.Var)])
print(sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True)), "active constraints")
```

Use `active=True` to skip deactivated components and `descend_into=False` to stay at the top level.

### `activate()` / `deactivate()` {#syn-activate}
**What it does:** temporarily removes a constraint, objective or block from what the solver sees, without deleting it. Great for comparing model variants or switching objectives.

```python
model.capacity.deactivate()      # solver ignores it
model.capacity.activate()        # back on
model.capacity["A"].deactivate() # a single index of an indexed constraint
```

===
id: ch05
kind: chapter
part: II
num: 5
title: Sets
lede: Sets define what things are indexed over: products, time periods, arcs, scenarios. Here are every way to create them and every operation you can do with them.
---
### `pyo.Set` {#syn-set}
**What it does:** declares a collection of index values (numbers, strings or tuples) used to index other components.

```python
model.A = pyo.Set(initialize=..., dimen=None, ordered=True, within=None, filter=None)
```

| Argument | Meaning |
|---|---|
| `initialize` | the members: a list, tuple, Python set, range, dict keys, pandas Series, or a function returning them |
| `dimen` | number of entries in each member (1 for scalars, 2 for pairs like arcs). Usually inferred |
| `ordered` | keep insertion order (default `True` since Pyomo 6); needed for `first`, `next`, … |
| `within` | a superset that every member must belong to (validation), e.g. `within=model.N * model.N` |
| `filter` | function `(model, value) -> bool` that keeps only some members |

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.FOODS = pyo.Set(initialize=["rice", "milk", "eggs"])
m.ARCS = pyo.Set(initialize=[("a", "b"), ("b", "c")], dimen=2)
m.EVEN = pyo.Set(initialize=range(10), filter=lambda m, i: i % 2 == 0)
print(list(m.FOODS), list(m.ARCS), list(m.EVEN))
print("milk" in m.FOODS, len(m.FOODS))
```

!!! warning "Common mistake"
    Initializing with a Python `set` (`{"b", "a"}`) gives an unpredictable order, so results and printouts may change between runs. Use a list or `sorted(...)` instead.

### `pyo.RangeSet` {#syn-rangeset}
**What it does:** an ordered set of integers.

```python
pyo.RangeSet(5)            # {1, 2, 3, 4, 5}   (one argument: 1..N)
pyo.RangeSet(0, 4)         # {0, 1, 2, 3, 4}   (start, end, both included)
pyo.RangeSet(0, 10, 2)     # {0, 2, 4, 6, 8, 10}
```

!!! warning "Common mistake"
    `RangeSet(N)` starts at **1**, unlike Python's `range(N)`, which starts at 0. When data comes from NumPy arrays (0-based), use `RangeSet(0, N-1)` or remember to shift the index.

### Set operations {#syn-set-operations}
Sets combine with Python operators. The result is a new (virtual) set.

| Operation | Syntax | Meaning |
|---|---|---|
| Union | `A | B` | members of A or B |
| Intersection | `A & B` | members of both |
| Difference | `A - B` | in A but not B |
| Symmetric difference | `A ^ B` | in exactly one |
| Cross product | `A * B` | all pairs (a, b) |

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.A = pyo.Set(initialize=[1, 2, 3]); m.B = pyo.Set(initialize=[3, 4])
print(list(m.A | m.B), list(m.A & m.B), list(m.A - m.B), list(m.A * m.B)[:3])
```

### Ordered-set methods {#syn-set-methods}
For ordered sets (the default), and especially for time periods:

| Method | Returns |
|---|---|
| `S.first()`, `S.last()` | first / last member |
| `S.next(x)`, `S.prev(x)` | member after / before x (error at the ends) |
| `S.nextw(x)`, `S.prevw(x)` | same, but **wraps around** cyclically |
| `S.ord(x)` | 1-based position of x |
| `S.at(k)` | member at 1-based position k |
| `len(S)`, `x in S` | size, membership |

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.T = pyo.Set(initialize=["Jan", "Feb", "Mar"])
print(m.T.first(), m.T.last(), m.T.next("Jan"), m.T.prev("Mar"), m.T.nextw("Mar"), m.T.ord("Feb"), m.T.at(3))
```

### Indexed sets {#syn-indexed-set}
**What it does:** one set per index value, for example the list of arcs leaving each node or the tasks allowed on each machine.

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.N = pyo.Set(initialize=["a", "b"])
m.OUT = pyo.Set(m.N, initialize={"a": ["b", "c"], "b": ["c"]})
print(list(m.OUT["a"]), list(m.OUT["b"]))
```

Indexed sets are the efficient alternative to filtering inside rules (see the performance notes in Chapter 16).

### Sparse index sets {#syn-sparse-set}
When only some combinations exist (roads between some cities, lanes in a supply chain), build a 2-D set of valid tuples and index everything by it instead of the full cross product:

```python
model.LANES = pyo.Set(initialize=[("P1","D1"), ("P1","D2"), ("P2","D2")], dimen=2)
model.flow  = pyo.Var(model.LANES, within=pyo.NonNegativeReals)   # 3 variables, not |P|×|D|
```

Iterating over a 2-D set yields tuples. Rules indexed by it receive the tuple's parts as separate arguments: `rule=lambda m, p, d: ...`.

===
id: ch06
kind: chapter
part: II
num: 6
title: Parameters
lede: Parameters hold the data of a model. Learn when to use Param, how to make it mutable for fast re-solves, and how defaults handle sparse data.
---
### `pyo.Param` {#syn-param}
**What it does:** holds fixed data (costs, capacities, demands), optionally indexed by sets.

```python
model.p = pyo.Param(*index_sets, initialize=..., default=None, mutable=False, within=pyo.Any)
```

| Argument | Meaning |
|---|---|
| `initialize` | a number (scalar Param), a dict `{index: value}` (tuple keys for multi-index), or a rule `(m, i) -> value` |
| `default` | value used for indices missing from `initialize` (sparse data) |
| `mutable` | if `True`, the value can be changed after the model is built and expressions update automatically |
| `within` / `domain` | validation domain, e.g. `pyo.NonNegativeReals`. Recent Pyomo versions warn if you omit it; `within=pyo.Any` silences the warning |

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.I = pyo.Set(initialize=["a", "b", "c"])
m.J = pyo.Set(initialize=[1, 2])
m.cost = pyo.Param(m.I, initialize={"a": 4, "b": 7, "c": 1})
m.dist = pyo.Param(m.I, m.J, initialize={("a", 1): 3.5, ("b", 2): 1.2}, default=0)
m.rate = pyo.Param(initialize=0.05, mutable=True)
print(m.cost["b"], m.dist["a", 1], m.dist["c", 2], pyo.value(m.rate))
```

### Mutable parameters {#syn-mutable}
**What it does:** with `mutable=True`, assigning a new value updates every expression that uses the parameter. You re-solve **without rebuilding** the model. This is the standard pattern for sensitivity analysis, Pareto fronts and decomposition (M02, H08, H10, R03, R08).

```python
model.budget = pyo.Param(initialize=100, mutable=True)
model.c = pyo.Constraint(expr=sum(...) <= model.budget)
for b in [80, 100, 120]:
    model.budget = b          # or model.budget.set_value(b)
    solver.solve(model)
```

!!! warning "Common mistake"
    Trying to change an **immutable** Param raises an error. Also, a Python number used directly in an expression (`expr=x <= 100`) is baked in permanently. If you want to change it later, make it a mutable Param.

### Param or plain Python data? {#syn-param-vs-python}
You can use ordinary Python dicts and lists directly inside expressions (`cost[i] * model.x[i]`), and many examples do. Use `pyo.Param` when you want:

- the data shown in `pprint()` and validated against a domain,
- **mutable** values for re-solving,
- the data to be part of an `AbstractModel` loaded from files.

Otherwise, plain Python data is perfectly fine and often faster to build.

===
id: ch07
kind: chapter
part: II
num: 7
title: Variables
lede: Decision variables: domains, bounds, initial values, fixing, and every attribute and method you will need.
---
### `pyo.Var` {#syn-var}
**What it does:** declares decision variables that the solver will choose.

```python
model.x = pyo.Var(*index_sets, within=pyo.Reals, bounds=None, initialize=None, dense=True)
```

| Argument | Meaning |
|---|---|
| `within` / `domain` | the variable's domain (see the table below). Default: `Reals` (free) |
| `bounds` | `(lower, upper)` tuple (use `None` for no bound), or a rule `(m, i) -> (lb, ub)` |
| `initialize` | starting value: a number, a dict or a rule. Important for nonlinear solvers |
| `dense` | create all indexed elements immediately (default `True`) |

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.I = pyo.Set(initialize=[1, 2, 3])
m.x = pyo.Var(m.I, within=pyo.NonNegativeReals, bounds=lambda m, i: (0, 10 * i), initialize=1.0)
m.open = pyo.Var(within=pyo.Binary)
m.n = pyo.Var(within=pyo.Integers, bounds=(-5, 5))
print([(m.x[i].lb, m.x[i].ub) for i in m.I], m.open.is_binary(), m.n.is_integer())
```

### Variable domains {#syn-domains}

| Domain | Values | Notes |
|---|---|---|
| `pyo.Reals` | any real number | default; "free" variable |
| `pyo.NonNegativeReals` | x ≥ 0 | most common for quantities |
| `pyo.NonPositiveReals` | x ≤ 0 | |
| `pyo.PositiveReals` | x > 0 | solvers treat it as x ≥ 0 |
| `pyo.NegativeReals` | x < 0 | |
| `pyo.Integers` | …, −1, 0, 1, … | makes the model a MILP/MINLP |
| `pyo.NonNegativeIntegers` | 0, 1, 2, … | counts |
| `pyo.PositiveIntegers` | 1, 2, … | |
| `pyo.Binary` | 0 or 1 | yes/no decisions |
| `pyo.UnitInterval` / `pyo.PercentFraction` | 0 ≤ x ≤ 1 | fractions |
| `pyo.Boolean` | True/False | for `BooleanVar`-style logic |

### Value, bounds and status attributes {#syn-var-attributes}

| Attribute / method | Meaning |
|---|---|
| `x.value` or `pyo.value(x)` | current value (`None` if never set) |
| `x.set_value(v)` or `x.value = v` | set the current value (e.g. an initial guess) |
| `x.lb`, `x.ub` | current lower / upper bound (`None` if unbounded) |
| `x.setlb(v)`, `x.setub(v)`, `x.bounds = (l, u)` | change bounds |
| `x.domain` | domain object; can be reassigned (`x.domain = pyo.Reals`) |
| `x.is_integer()`, `x.is_binary()`, `x.is_continuous()` | type checks |
| `x.stale` | `True` if the last solve did not set this variable's value |

### `fix()` and `unfix()` {#syn-fix}
**What it does:** `x.fix(v)` turns a variable into a constant at value `v` (or at its current value if `v` is omitted). The solver does not change it. `x.unfix()` makes it free again. `x.fixed` tells you the status.

Fixing is how you:

- evaluate a given decision (fix first-stage variables, re-solve the second stage: H04, R04, R07),
- encode eligibility rules (forbid an assignment: H06),
- set initial conditions in dynamic models (H07),
- get duals of a MILP (fix integers, re-solve the LP).

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.x = pyo.Var([1, 2], bounds=(0, 10))
m.o = pyo.Objective(expr=m.x[1] + m.x[2], sense=pyo.maximize)
m.x[1].fix(3)
pyo.SolverFactory("highs").solve(m)
print(pyo.value(m.x[1]), pyo.value(m.x[2]), m.x[1].fixed)
m.x[1].unfix()
```

Fixing a whole indexed variable is `m.x.fix(0)`. Fixing integer variables at their current values is also available as a transformation: `pyo.TransformationFactory("core.fix_discrete").apply_to(m)`.

### Initial values {#syn-initialize}
For LP/MILP solvers, initial values are mostly ignored (some MILP solvers can use them as a warm start). For **nonlinear** solvers they matter a lot: the solver starts from them and may converge to different local optima, or fail, from different starts. Example H07 shows a dynamic model that fails without a reasonable initial guess for one state variable.

```python
model.r = pyo.Var(bounds=(0.5, 20), initialize=3.0)
for t in model.t:
    model.S[t] = 0.99 - 0.5 * t / 160        # assigning to a Var sets its value
```

### `pyo.BooleanVar` {#syn-booleanvar}
**What it does:** a logical True/False variable for **logical constraints** in Pyomo.GDP (Chapter 15). It is not the same as a binary variable, but it can be converted to binaries by transformations.

```python
model.Y = pyo.BooleanVar([1, 2, 3])
model.logic = pyo.LogicalConstraint(expr=pyo.exactly(1, model.Y))
```

===
id: ch08
kind: chapter
part: II
num: 8
title: Expressions and Functions
lede: How to write algebra in Pyomo: sums, products, named expressions, nonlinear functions, and what Python features you must not use on variables.
---
### Arithmetic on components {#syn-arithmetic}
Variables, parameters and numbers combine with `+ - * / **` into expressions. Comparisons `<=`, `>=`, `==` turn expressions into constraint relations.

```python
2*m.x + 3*m.y            # linear
m.x * m.y                # bilinear (nonlinear)
m.x**2, m.x**0.5         # powers (nonlinear)
m.x / m.y                # division by a variable (nonlinear)
```

### `sum()` and `pyo.quicksum()` {#syn-sum}
**What they do:** add many terms. Python's built-in `sum` with a generator works everywhere. `pyo.quicksum` builds large linear sums faster.

```python
sum(m.c[i] * m.x[i] for i in m.I)
pyo.quicksum(m.c[i] * m.x[i] for i in m.I)
sum(m.x[i, j] for i in m.I for j in m.J if (i, j) in m.ARCS)    # double sum with a condition
```

### `pyo.sum_product()` and `pyo.summation()` {#syn-sum-product}
**What they do:** shortcuts for dot products of identically indexed components.

```python show
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.I = pyo.Set(initialize=[1, 2, 3])
m.c = pyo.Param(m.I, initialize={1: 2, 2: 3, 3: 4})
m.x = pyo.Var(m.I, initialize=1)
print(pyo.value(pyo.sum_product(m.c, m.x)), pyo.value(pyo.summation(m.x)))   # Σ c·x = 9, Σ x = 3
```

### `pyo.Expression` {#syn-expression}
**What it does:** a **named** piece of algebra that you can reuse in several places, print and evaluate. It is *not* a variable: the solver never sees it as a separate unknown; it is substituted wherever it is used.

```python
model.cost_t = pyo.Expression(model.T, rule=lambda m, t: m.c[t]*m.P[t] + m.h*m.I[t])
model.total = pyo.Objective(expr=sum(model.cost_t[t] for t in model.T))
print(pyo.value(model.cost_t["Jan"]))      # evaluate after solving
```

Use Expressions for cost breakdowns you want to report (E09, H04), residuals (M06) and network layers (R01).

### Nonlinear functions {#syn-functions}
Use Pyomo's versions. They build expression nodes that solvers can differentiate.

| Function | Meaning |
|---|---|
| `pyo.exp(x)`, `pyo.log(x)`, `pyo.log10(x)` | exponential, natural log, base-10 log |
| `pyo.sqrt(x)` | square root |
| `pyo.sin, cos, tan, asin, acos, atan` | trigonometric |
| `pyo.sinh, cosh, tanh, asinh, acosh, atanh` | hyperbolic |
| `abs(x)` | absolute value (non-smooth: prefer the linear trick in Chapter 14) |
| `pyo.Expr_if(IF=cond, THEN=a, ELSE=b)` | conditional expression (non-smooth; few solvers support it well) |

!!! warning "Common mistake"
    `math.exp(m.x)` or `np.log(m.x)` raise errors or silently produce garbage, because those functions need numbers, not expressions. Always use `pyo.exp`, `pyo.log`, and so on. Also keep arguments in a safe domain: give `x` a positive lower bound before writing `pyo.log(x)` or `pyo.sqrt(x)`.

### `pyo.value()` {#syn-value}
**What it does:** evaluates any Pyomo object to a plain number using current variable values: variables, params, expressions, objectives, even whole constraint bodies.

```python
pyo.value(m.x)                 # a variable
pyo.value(m.obj)               # the objective
pyo.value(2*m.x + m.y)         # any expression
pyo.value(m.con.body)          # left-hand side of a constraint
```

`pyo.value(expr, exception=False)` returns `None` instead of raising an error if some variable has no value.

### `pyo.inequality()` {#syn-inequality}
**What it does:** writes a **ranged** (double-sided) relation `lower ≤ expr ≤ upper` in one constraint.

```python
model.c = pyo.Constraint(expr=pyo.inequality(3, sum(model.x[i] for i in model.I), 5))
# equivalent tuple form:
model.c = pyo.Constraint(expr=(3, sum(model.x[i] for i in model.I), 5))
```

Python's chained comparison `3 <= expr <= 5` **does not work** with Pyomo expressions. Use `inequality()` or the tuple form.

### Inspecting expressions {#syn-expr-tools}
Useful when debugging or writing generic tools:

```python show
import pyomo.environ as pyo
from pyomo.core.expr import identify_variables
m = pyo.ConcreteModel()
m.x = pyo.Var(); m.y = pyo.Var()
e = 3 * m.x**2 + m.x * m.y + 4
print(e)                                              # human-readable form
print(e.polynomial_degree())                          # 2 → quadratic
print([v.name for v in identify_variables(e)])        # variables it contains
```

### What you cannot do with variables {#syn-no-python-logic}
Because expressions are symbolic, these are **not allowed** on variables inside a model:

| Don't write | Why | Do this instead |
|---|---|---|
| `if m.x > 3:` | the value is unknown at build time | binary + big-M, or GDP (Ch. 14–15) |
| `max(m.x, m.y)`, `min(...)` | Python compares objects, not values | auxiliary variable z ≥ x, z ≥ y (Ch. 14) |
| `math.log(m.x)`, `np.exp(m.x)` | need numbers | `pyo.log`, `pyo.exp` |
| `round(m.x)`, `int(m.x)` | not algebraic | declare the variable `Integers` |
| `m.x in some_list` | not algebraic | binary selection variables |

Logic on **data and indices** is fine and common: `if t == m.T.first():`, `if cost[i] > 0:`, `return pyo.Constraint.Skip if i == j else ...`.
