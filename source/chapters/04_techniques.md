id: ch14
kind: chapter
part: II
num: 14
title: Modeling Techniques Cookbook
lede: Recipes that turn "if", "or", "max", absolute values, fixed costs and non-linear shapes into constraints solvers understand.
---
## Which recipe do I need?

| I want to model… | Recipe | Example |
|---|---|---|
| "if y = 0 then x = 0" | big-M switch | M04, M01 |
| a fixed cost paid only when an activity happens | fixed charge | M01, M10 |
| "either constraint A or constraint B" | disjunction (big-M or GDP) | M08, H05 |
| "at most k of these" / "exactly one" | cardinality with binaries | E04, M07 |
| "if A then B" for yes/no decisions | logical implication | E05 (try-it) |
| \|x\| or a deviation | absolute value | M06 |
| max/min of several expressions | minimax / maximin | M03 (try-it) |
| product of a binary and a continuous variable | exact linearization | below |
| product of two binaries | AND linearization | below |
| a curve given by points | piecewise linear | M09 |
| a ratio of linear expressions | linearize by multiplying through | E06 |
| preferences that may be violated | soft constraints / penalties | M03, H06 |
| identical machines or bins | symmetry breaking | M07 |

### Big-M switch {#syn-big-m}
**Goal:** a continuous variable may be positive only if a binary is 1.

```model
x ≤ M·y,   y ∈ {0,1},   M = a valid upper bound on x
```

```python
model.on_off = pyo.Constraint(model.T, rule=lambda m, t: m.x[t] <= M[t] * m.y[t])
```

**Choose the smallest valid M** (capacity, remaining demand, bound from data). Huge values like 10⁹ weaken the LP relaxation and cause numerical errors where tiny violations are "allowed" (y = 10⁻⁹ permits x = 1).

### Fixed charge {#syn-fixed-charge}
**Goal:** pay *F* once if any production happens, plus *c* per unit.

```model
cost = F·y + c·x,   x ≤ U·y,   y ∈ {0,1}
```

Minimization makes y = 0 whenever x = 0, so no extra constraint is needed.

### Either–or constraints {#syn-either-or}
**Goal:** at least one of two constraints must hold.

```model
g₁(x) ≤ b₁ + M·(1 − z)
g₂(x) ≤ b₂ + M·z,          z ∈ {0,1}
```

With GDP you write the logic directly and let Pyomo reformulate (Chapter 15, H05):

```python
model.d = Disjunction(expr=[[g1 <= b1], [g2 <= b2]])
```

### Cardinality and selection {#syn-cardinality}

```python
sum(m.y[i] for i in m.I) == 1          # exactly one
sum(m.y[i] for i in m.I) <= k          # at most k
sum(m.y[i] for i in m.I) >= 1          # at least one
m.y["A"] + m.y["B"] <= 1               # A and B are mutually exclusive
```

### Logical implications between binaries {#syn-implication}

| Logic | Linear constraint |
|---|---|
| if a then b | a ≤ b |
| if a then not b | a + b ≤ 1 |
| a if and only if b | a = b |
| c = a AND b | c ≤ a, c ≤ b, c ≥ a + b − 1 |
| c = a OR b | c ≥ a, c ≥ b, c ≤ a + b |
| c = NOT a | c = 1 − a |

### Absolute value {#syn-absolute-value}
**Goal:** minimize |e| (or keep |e| ≤ d) for a linear expression e.

```model
t ≥ e,   t ≥ −e,   minimize t         (t then equals |e| at the optimum)
```

This works because minimization pushes *t* down onto the larger of e and −e. It does **not** work if you *maximize* |e|; that requires binaries. Example M06 uses it for least-absolute-deviation regression.

### Minimax and maximin {#syn-minimax}
**Goal:** minimize the largest of several expressions (worst case, makespan, fairness).

```model
minimize z   subject to   z ≥ f_k(x)   for every k
```

```python
model.z = pyo.Var()
model.worst = pyo.Constraint(model.K, rule=lambda m, k: m.z >= f[k](m))
model.obj = pyo.Objective(expr=model.z)
```

The makespan `C_max ≥ completion of each job` in H05 is exactly this.

### Product of a binary and a continuous variable {#syn-binary-times-continuous}
**Goal:** w = y·x with y ∈ {0,1} and 0 ≤ x ≤ U. This is **exact**, not an approximation:

```model
w ≤ U·y,   w ≤ x,   w ≥ x − U·(1 − y),   w ≥ 0
```

### Product of two binaries {#syn-binary-product}
w = a·b is the AND rule from the logic table: w ≤ a, w ≤ b, w ≥ a + b − 1.

### McCormick envelopes (bilinear relaxation) {#syn-mccormick}
**Goal:** relax w = x·y for continuous x ∈ [xL, xU], y ∈ [yL, yU]. These four inequalities give the tightest convex relaxation of a single bilinear term. They are used for bounds in global optimization (H09's try-it):

```model
w ≥ xL·y + x·yL − xL·yL        w ≥ xU·y + x·yU − xU·yU
w ≤ xU·y + x·yL − xU·yL        w ≤ xL·y + x·yU − xL·yU
```

### Piecewise-linear functions {#syn-piecewise}
**Goal:** y = f(x) where f is given by breakpoints (costs with discounts, efficiency curves, approximations of nonlinear functions).

```python
model.pw = pyo.Piecewise(model.y, model.x,              # y = f(x); indexed form: Piecewise(I, y, x, ...)
                         pw_pts=[0, 10, 20, 30],          # breakpoints of x
                         f_rule=[0, 50, 80, 95],          # f at the breakpoints (list, dict or function)
                         pw_constr_type="EQ",             # "EQ", "LB" (y ≥ f) or "UB" (y ≤ f)
                         pw_repn="SOS2")                  # representation
```

| `pw_repn` | Uses | When |
|---|---|---|
| `"SOS2"` | SOS2 constraints | solver supports SOS (Gurobi, CPLEX, CBC) |
| `"INC"`, `"DCC"`, `"DLOG"`, `"LOG"`, `"BIGM_BIN"` | binary variables | any MILP solver; DLOG/LOG scale best for many pieces |
| `"CC"` | convex combination | convex f with minimization (or concave with maximization) |

Where possible, choose `pw_constr_type` to exploit convexity. Minimizing a convex f with `"LB"` needs **no binaries** at all.

### SOS constraints {#syn-sos}
**What it does:** `pyo.SOSConstraint` declares Special Ordered Sets. In SOS1, at most one variable is nonzero. In SOS2, at most two *adjacent* variables are nonzero. Supported by Gurobi, CPLEX and CBC.

```python
model.sos = pyo.SOSConstraint(var=model.lam, sos=2)      # lam over an ordered index
```

### Ratios {#syn-ratio}
**Goal:** a ratio constraint (Σ aᵢxᵢ) / (Σ xᵢ) ≥ r. Multiply through by the (positive) denominator: Σ aᵢxᵢ ≥ r·Σ xᵢ, which is linear (E06). For a ratio *objective* (maximize efficiency), use the Charnes–Cooper transformation or Dinkelbach's iterative method.

### Soft constraints and penalties {#syn-soft-constraints}
**Goal:** allow a rule to be violated at a cost. Add a non-negative slack variable and penalize it:

```python
model.short = pyo.Var(model.S, within=pyo.NonNegativeReals)
model.dem = pyo.Constraint(model.S, rule=lambda m, s: sum(m.x[w, s] for w in m.W) + m.short[s] >= m.d[s])
model.obj = pyo.Objective(expr=transport_cost + 1000 * sum(model.short[s] for s in model.S))
```

Soft constraints also keep models **feasible** while you debug: if the penalty variables are nonzero in the solution, you have found the conflicting requirement.

### Symmetry breaking {#syn-symmetry}
**Goal:** remove equivalent solutions created by identical objects (machines, vehicles, bins). Typical constraints: use objects in order (y_b ≥ y_{b+1}, M07), or assign item 1 to object 1. Symmetry breaking can cut solve times by orders of magnitude.

===
id: ch15
kind: chapter
part: II
num: 15
title: Advanced Extensions: GDP, DAE, Units and Transformations
lede: Logic-based modeling with Pyomo.GDP, differential equations with pyomo.dae, physical units, and the transformation system that rewrites models.
---
## Pyomo.GDP: logic-based modeling
**Generalized Disjunctive Programming** lets you write discrete choices as logic ("either this set of constraints or that one") instead of hand-crafted big-M constraints. Pyomo then **reformulates** the logic automatically. Import from `pyomo.gdp`.

### `Disjunct` {#syn-disjunct}
**What it does:** a block of constraints that is enforced only if the disjunct is selected. Every Disjunct has an `indicator_var` (a BooleanVar) that is True when selected.

```python
from pyomo.gdp import Disjunct, Disjunction
model.small = Disjunct()
model.small.c = pyo.Constraint(expr=model.x <= 10)
model.large = Disjunct()
model.large.c = pyo.Constraint(expr=model.x >= 50)
```

### `Disjunction` {#syn-disjunction}
**What it does:** requires exactly one of a list of Disjuncts to be true (set `xor=False` for "at least one").

```python
model.size = Disjunction(expr=[model.small, model.large])
# shortcut: give constraint lists directly and Pyomo creates the Disjuncts
model.size = Disjunction(expr=[[model.x <= 10], [model.x >= 50]])
# indexed, with a rule (R06):
model.no_overlap = Disjunction(model.PAIRS, rule=lambda m, i, j: [[...], [...], [...], [...]])
```

### Logical constraints {#syn-logical}
**What it does:** relates Boolean variables and indicator variables with logic operators. Convert to linear constraints with the `core.logical_to_linear` transformation, or let the GDP transformations handle it.

| Function / operator | Meaning |
|---|---|
| `Y1.implies(Y2)` or `pyo.implies(Y1, Y2)` | if Y1 then Y2 |
| `pyo.land(Y1, Y2)`, `Y1 & Y2` | and |
| `pyo.lor(Y1, Y2)`, `Y1 | Y2` | or |
| `~Y1`, `pyo.lnot(Y1)` | not |
| `pyo.equivalent(Y1, Y2)` | if and only if |
| `pyo.xor(Y1, Y2)` | exactly one of two |
| `pyo.exactly(n, Ys)`, `atleast`, `atmost` | cardinality |

```python
model.logic = pyo.LogicalConstraint(expr=model.large.indicator_var.implies(model.Y["buy_crane"]))
```

### GDP transformations and solvers {#syn-gdp-transform}

```python
pyo.TransformationFactory("gdp.bigm").apply_to(model)     # compact; needs bounded variables (or bigM=...)
pyo.TransformationFactory("gdp.hull").apply_to(model)     # tighter relaxation, larger model
pyo.SolverFactory("gdpopt.loa").solve(model, mip_solver="highs", nlp_solver="ipopt")   # logic-based outer approximation
```

After a big-M or hull transformation, solve with any MILP/MINLP solver as usual. Read the decisions with `pyo.value(model.small.indicator_var)`. R06 compares big-M and hull on the same model.

!!! warning "Common mistake"
    Unbounded variables inside disjuncts. `gdp.bigm` computes M values from variable bounds; without bounds it raises an error asking for `bigM` values. Bound every variable that appears in a disjunct.

## pyomo.dae: differential equations
`pyomo.dae` lets you write ordinary and partial differential equations directly, then **discretizes** them into algebraic equations (H07).

### `ContinuousSet` {#syn-continuousset}
**What it does:** a continuous domain such as time t ∈ [0, T]. Discretization later adds points to it.

```python
from pyomo.dae import ContinuousSet, DerivativeVar
model.t = ContinuousSet(bounds=(0, 10))
model.x = pyo.Var(model.t)                  # a function of time
```

### `DerivativeVar` {#syn-derivativevar}
**What it does:** a variable representing dx/dt (or higher or partial derivatives), linked to `x` by the discretization.

```python
model.dxdt = DerivativeVar(model.x, wrt=model.t)                      # first derivative
model.d2x = DerivativeVar(model.x, wrt=(model.t, model.t))            # second derivative
model.ode = pyo.Constraint(model.t, rule=lambda m, t: m.dxdt[t] == -0.5 * m.x[t])
model.x[0].fix(1.0)                                                   # initial condition
```

### Discretization transformations {#syn-dae-discretize}

```python
disc = pyo.TransformationFactory("dae.finite_difference")
disc.apply_to(model, wrt=model.t, nfe=100, scheme="BACKWARD")        # or "FORWARD", "CENTRAL"

disc = pyo.TransformationFactory("dae.collocation")
disc.apply_to(model, wrt=model.t, nfe=20, ncp=3, scheme="LAGRANGE-RADAU")   # higher accuracy
disc.reduce_collocation_points(model, var=model.u, ncp=1, contset=model.t)  # piecewise-constant control
```

`nfe` is the number of finite elements; `ncp` the collocation points per element. Integrals can be written with `pyomo.dae.Integral` or, often more robustly, as an extra state variable whose derivative is the integrand (H07).

## Units of measurement {#syn-units}
**What it does:** attaches physical units to variables and parameters and checks consistency. This catches errors like adding kW to kWh.

```python
from pyomo.environ import units as u
from pyomo.util.check_units import assert_units_consistent
model.P = pyo.Var(units=u.kW)
model.E = pyo.Var(units=u.kWh)
model.c = pyo.Constraint(expr=model.E == model.P * 2 * u.hour)
assert_units_consistent(model)            # raises an error if units do not match
```

## Transformations {#syn-transformations}
**What it does:** `pyo.TransformationFactory(name).apply_to(model)` rewrites a model in place (or `create_using(model)` to get a new copy). Useful ones:

| Name | Effect |
|---|---|
| `core.relax_integer_vars` | make integer/binary variables continuous (LP relaxation) |
| `core.fix_discrete` | fix integer variables at their current values |
| `core.logical_to_linear` | turn logical constraints into linear constraints over binaries |
| `gdp.bigm`, `gdp.hull` | reformulate disjunctions |
| `dae.finite_difference`, `dae.collocation` | discretize differential equations |
| `contrib.deactivate_trivial_constraints` | remove constraints with no variables left |
| `contrib.detect_fixed_vars` | fix variables whose bounds are equal |

## Ecosystem packages {#syn-ecosystem}

| Package | Purpose | In this book |
|---|---|---|
| `mpi-sppy` | stochastic programming: extensive form, progressive hedging, parallel bounds | R04 |
| `pyomo.contrib.parmest` | parameter estimation and uncertainty | R05 |
| `pyomo.contrib.mindtpy` | MINLP decomposition (outer approximation, ECP) | – |
| `pyomo.contrib.gdpopt` | logic-based GDP algorithms | R06 (try-it) |
| `pyomo.contrib.pynumero` | numerical linear algebra and NLP interfaces for algorithm research | – |
| `pyomo.contrib.iis` | infeasibility analysis (IIS) | Chapter 16 |
| OMLT | embed neural networks and tree ensembles | R01 |
| IDAES | process systems modeling built on Pyomo | – |

===
id: ch16
kind: chapter
part: II
num: 16
title: Research Workflow: Performance, Debugging and Reproducibility
lede: Building large models fast, finding out why a model is infeasible, running experiments reliably and reporting computational results.
---
## Building large models fast
Model *construction* in Python can take longer than the solve for big instances. Common speed-ups:

1. **Never filter a large set inside every constraint.** `sum(m.f[i, j] for (i, j) in m.A if j == n)` loops over all arcs for every node: O(|N|·|A|). Precompute adjacency once:

```python
from collections import defaultdict
out_arcs, in_arcs = defaultdict(list), defaultdict(list)
for (i, j) in arcs:
    out_arcs[i].append(j); in_arcs[j].append(i)
model.bal = pyo.Constraint(model.N, rule=lambda m, n:
    sum(m.f[n, j] for j in out_arcs[n]) - sum(m.f[i, n] for i in in_arcs[n]) == b[n])
```

2. **Index by sparse sets** of valid combinations, not full cross products (Chapter 5).
3. **Use `pyo.quicksum`** for very long linear sums.
4. **Re-solve instead of rebuild:** mutable Params plus persistent or APPSI solvers (Chapter 11).
5. **Measure** where time goes:

```python
import time
t0 = time.time(); m = build_model(data); t1 = time.time()
res = solver.solve(m); t2 = time.time()
print(f"build {t1 - t0:.1f}s, solve {t2 - t1:.1f}s")
```

Pyomo also has a built-in timing report: `from pyomo.common.timing import report_timing; report_timing()` before building.

## Reading a MILP solver log
Run with `tee=True`. The columns differ by solver, but always look for:

- **Presolve** reductions: how many rows and columns were removed (big reductions can hint at redundant or fixed parts of your model).
- **Root LP bound** vs **first incumbent**: a large gap at the root means a weak formulation.
- **Nodes explored**, the **best bound** and the **incumbent** over time: if the bound barely moves, strengthen the formulation (tighter M, valid inequalities, symmetry breaking). If the incumbent is poor, try better heuristics or a warm start.
- The final **gap** and the **termination reason**.

## When the model is infeasible
A systematic approach:

1. **Check the data.** Does total supply cover total demand? Are bounds consistent (lb ≤ ub)? Are units consistent?
2. **Shrink the instance** to the smallest one that is still infeasible.
3. **Relax with slacks.** Add non-negative slack variables to suspicious constraint groups and minimize their sum. Non-zero slacks point to the conflict (Chapter 14).
4. **Deactivate constraint groups** one at a time (`model.group.deactivate()`) until the model becomes feasible.
5. **Log violated constraints** at a candidate point:

```python
from pyomo.util.infeasible import log_infeasible_constraints, log_infeasible_bounds
import logging
log_infeasible_constraints(model, log_expression=True, log_variables=True)
log_infeasible_bounds(model)
logging.getLogger("pyomo.util.infeasible").setLevel(logging.INFO)
```

6. **Compute an Irreducible Infeasible Subsystem (IIS)**, a minimal set of conflicting constraints. With a commercial solver: `from pyomo.contrib.iis import write_iis; write_iis(model, "conflict.ilp", solver="gurobi")`. With open-source solvers, Pyomo provides `pyomo.contrib.iis.compute_infeasibility_explanation(model, solver)` (Pyomo 6.7 and later), which searches for a minimal conflicting set using elastic relaxations.

## When the model is unbounded
A variable can improve the objective forever. Usually a variable lacks a bound or a constraint is missing (e.g., forgot `NonNegativeReals`, forgot a capacity). Temporarily give all variables large bounds (e.g., ±10⁶), solve, and see which variables sit at those artificial bounds.

## Numerical trouble
Symptoms: solutions that slightly violate constraints, "optimal" results that change with tiny data changes, Ipopt failing with restoration errors. Remedies:

- **Scale** the data: choose units so that coefficients lie roughly between 10⁻³ and 10⁴ (tons instead of grams, $1000 instead of $).
- **Avoid huge big-M values.**
- **Give nonlinear models good initial values and bounds** that keep functions defined (log, sqrt, division).
- Use Ipopt's scaling options or Pyomo's `scaling_factor` suffix with the `core.scale_model` transformation.

## Reproducible experiments
- **Fix random seeds** for every data generator (`np.random.default_rng(seed)`); every example in this book does.
- **Record versions:** Python, Pyomo, solver, OS. `pyomo.__version__` (after `import pyomo`) gives Pyomo's; most solvers print theirs in the log.
- **Separate build, solve and analysis** into functions or scripts, and save raw results (CSV/JSON) before making plots.
- **Loop over instances and settings in code**, saving one row per run: instance, seed, method, status, objective, bound, gap, build time, solve time.
- **Use time limits** in batch experiments so one hard instance cannot block the rest, and record the termination condition.

## Reporting computational results
What a good computational section in a paper includes:

| Item | Example |
|---|---|
| Hardware | CPU model, cores used, RAM |
| Software | Python 3.13, Pyomo 6.11, HiGHS 1.x (or Gurobi 11), OS |
| Solver settings | time limit, relative gap, threads, non-default options |
| Instance description | sizes (variables, binaries, constraints), how data was generated or obtained |
| Per-instance results | objective, best bound, gap, time, termination status |
| Aggregates | averages and spreads over random seeds; performance profiles for many instances |
| Code availability | repository link, licence, instructions to reproduce |

Model statistics are easy to collect:

```python
nv = sum(1 for _ in m.component_data_objects(pyo.Var, active=True))
nb = sum(1 for v in m.component_data_objects(pyo.Var, active=True) if v.is_binary())
nc = sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))
```
