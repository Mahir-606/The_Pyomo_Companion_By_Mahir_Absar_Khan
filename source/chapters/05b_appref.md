id: appRef
kind: appendix
num: B
title: Complete Syntax Reference List
lede: Every Pyomo construct you need for coursework and research, one row each: what to type, what it means, and its structure.
---
Each table row gives the **syntax** as you type it, its **meaning** in one line, and its **structure**: the call shape or a one-line example. Everything assumes `import pyomo.environ as pyo`. In the examples, `m` is a model, `i`, `j` are indices and `I`, `J` are sets. For longer explanations and tested examples, follow the Syntax Index to the matching entry in Part II.

## Models and blocks

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| `pyo.ConcreteModel()` | Model built immediately with data you have now; the usual choice | `m = pyo.ConcreteModel(name="Diet")` |
| `pyo.AbstractModel()` | Model structure without data; data is added later | `m = pyo.AbstractModel()` then `inst = m.create_instance("data.dat")` |
| `m.create_instance(data)` | Builds a concrete instance of an abstract model | `inst = m.create_instance({None: {...}})` or a `.dat` file name |
| `m.name = Component(...)` | Attaches a component; the attribute name becomes its name | `m.x = pyo.Var()` |
| `pyo.Block()` | Sub-model inside a model, with its own components | `m.b = pyo.Block()`; `m.b.y = pyo.Var()` |
| `pyo.Block(I, rule=f)` | One sub-model per index (scenarios, plants, periods) | `def f(b, s): b.y = pyo.Var()`; `m.scen = pyo.Block(m.S, rule=f)` |
| `b.model()` / `b.parent_block()` | Top-level model / the block one level up | `m0 = b.model()` |
| `m.clone()` | Independent deep copy of a model | `m2 = m.clone()` |
| `m.add_component(name, c)` | Adds a component by a name string | `m.add_component("cap_A", pyo.Constraint(expr=...))` |
| `setattr` / `getattr` | Plain-Python way to add or fetch by name | `setattr(m, "x", pyo.Var())`; `getattr(m, "x")` |
| `m.component(name)` | Fetches a component by name (`None` if absent) | `c = m.component("cap_A")` |
| `m.del_component(c)` | Removes a component | `m.del_component(m.old_con)` |
| `m.pprint()` | Prints component definitions | `m.pprint()` or `m.x.pprint()` |
| `m.display()` | Prints current values | `m.display()` or `m.x.display()` |
| `m.component_objects(T)` | Iterates whole components of type T | `for v in m.component_objects(pyo.Var): ...` |
| `m.component_data_objects(T)` | Iterates every scalar element of type T | `for v in m.component_data_objects(pyo.Var, active=True): ...` |
| `c.deactivate()` / `c.activate()` | Hides / restores a constraint, objective or block from the solver | `m.capacity.deactivate()`; `m.capacity["A"].activate()` |
| `c.active` | True if the component is active | `if m.capacity.active: ...` |

Reserved names that cannot be component names include `load`, `solve`, `name`, `model`, `clone`, `write`, `display`, `pprint`.

## Sets

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| `pyo.Set(initialize=...)` | Collection of index values (numbers, strings, tuples) | `m.I = pyo.Set(initialize=["a", "b", "c"])` |
| `dimen=` | Number of entries per member (2 for pairs such as arcs) | `m.A = pyo.Set(initialize=[("a","b")], dimen=2)` |
| `within=` | Validates members against a superset | `pyo.Set(within=m.N * m.N, initialize=arcs)` |
| `filter=` | Keeps only members passing a test | `pyo.Set(initialize=range(10), filter=lambda m, i: i % 2 == 0)` |
| `ordered=` | Keeps insertion order (default True) | `pyo.Set(initialize=months, ordered=True)` |
| `pyo.RangeSet(N)` | Integers 1..N | `m.T = pyo.RangeSet(24)` |
| `pyo.RangeSet(a, b, step)` | Integers a..b (both included) | `pyo.RangeSet(0, 9)`; `pyo.RangeSet(0, 10, 2)` |
| <code>A &#124; B</code> | Union | <code>m.U = m.A &#124; m.B</code> |
| `A & B` | Intersection | `m.A & m.B` |
| `A - B` | Difference | `m.A - m.B` |
| `A ^ B` | Symmetric difference (in exactly one) | `m.A ^ m.B` |
| `A * B` | Cross product: all pairs | `pyo.Var(m.A * m.B)` |
| `S.first()` / `S.last()` | First / last member of an ordered set | `if t == m.T.first(): ...` |
| `S.next(x)` / `S.prev(x)` | Member after / before x (error at the ends) | `m.I[m.T.prev(t)]` |
| `S.nextw(x)` / `S.prevw(x)` | Same, but wraps around cyclically | `m.T.nextw(m.T.last())` gives the first |
| `S.ord(x)` / `S.at(k)` | 1-based position of x / member at position k | `m.T.ord("Feb")` → 2 |
| `len(S)`, `x in S` | Size and membership | `if (i, j) in m.A: ...` |
| `pyo.Set(I, initialize=dict)` | Indexed set: one set per index | `m.OUT = pyo.Set(m.N, initialize={"a": ["b", "c"]})` |
| `pyo.Any` | Domain accepting anything | `pyo.Param(m.I, within=pyo.Any)` |

## Parameters

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| `pyo.Param(initialize=v)` | Scalar data value | `m.budget = pyo.Param(initialize=100)` |
| `pyo.Param(I, initialize=dict)` | Indexed data, one value per index | `m.cost = pyo.Param(m.I, initialize={"a": 4, "b": 7})` |
| `pyo.Param(I, J, initialize={(i,j): v})` | Two-index data: tuple keys | `m.dist = pyo.Param(m.I, m.J, initialize={("a", 1): 3.5})` |
| `initialize=rule` | Values computed by a function | `pyo.Param(m.I, initialize=lambda m, i: 2 * i)` |
| `default=` | Value for indices missing from the data | `pyo.Param(m.I, m.J, initialize=d, default=0)` |
| `mutable=True` | Value can change later; expressions update automatically | `m.rate = pyo.Param(initialize=0.05, mutable=True)` |
| `m.p = v` / `m.p.set_value(v)` | Changes a mutable Param | `m.rate = 0.07`; `m.cap["A"] = 120` |
| `within=` / `domain=` | Validates values | `pyo.Param(m.I, within=pyo.NonNegativeReals)` |
| `pyo.value(m.p)` | Reads a Param as a number | `pyo.value(m.rate)` |

Plain Python dicts and numbers also work inside expressions. Use a Param when you need validation, `pprint()` output, mutable re-solving, or an AbstractModel.

## Variables and domains

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| `pyo.Var()` | One decision variable | `m.x = pyo.Var(within=pyo.NonNegativeReals)` |
| `pyo.Var(I, J, ...)` | A family of variables, one per index combination | `m.flow = pyo.Var(m.W, m.S, within=pyo.NonNegativeReals)` |
| `within=` / `domain=` | Allowed values (see the domain rows below) | `pyo.Var(m.I, within=pyo.Binary)` |
| `bounds=(lb, ub)` | Lower and upper limits (`None` = no limit) | `pyo.Var(bounds=(0, 100))` |
| `bounds=rule` | Bounds per index | `pyo.Var(m.I, bounds=lambda m, i: (0, cap[i]))` |
| `initialize=` | Starting value (important for nonlinear solvers) | `pyo.Var(initialize=3.0)`; a dict or rule also works |
| `pyo.Reals` | Any real number (the default, a free variable) | `within=pyo.Reals` |
| `pyo.NonNegativeReals` / `pyo.NonPositiveReals` | x ≥ 0 / x ≤ 0 | quantities, flows |
| `pyo.PositiveReals` / `pyo.NegativeReals` | x > 0 / x < 0 (solvers treat as ≥ 0 / ≤ 0) | rarely needed |
| `pyo.Integers` / `pyo.NonNegativeIntegers` / `pyo.PositiveIntegers` | Whole numbers; makes the model a MILP/MINLP | counts of staff, trucks |
| `pyo.Binary` | 0 or 1 | yes/no decisions |
| `pyo.UnitInterval` / `pyo.PercentFraction` | 0 ≤ x ≤ 1 | fractions, shares |
| `x.value` / `pyo.value(x)` | Current value of a variable | `pyo.value(m.x["a"])` |
| `x.set_value(v)` / `x.value = v` | Sets the current value (an initial guess) | `m.r.set_value(4.0)` |
| `x.lb`, `x.ub` | Current bounds | `print(m.x.lb, m.x.ub)` |
| `x.setlb(v)`, `x.setub(v)` | Changes a bound | `m.x[i].setub(50)` |
| `x.fix(v)` / `x.unfix()` | Freezes a variable at a value / frees it | `m.K.fix(250)`; `m.x.fix(0)` fixes the whole family |
| `x.fixed` | True if fixed | `if m.K.fixed: ...` |
| `x.is_binary()`, `x.is_integer()`, `x.is_continuous()` | Type checks | used to count binaries |
| `x.stale` | True if the last solve did not set this value | debugging |
| `m.x.extract_values()` | Dict {index: value} for a whole variable family | `pd.Series(m.x.extract_values())` |
| `pyo.BooleanVar(I)` | Logical True/False variable for GDP logic | `m.Y = pyo.BooleanVar([1, 2, 3])` |

## Expressions and functions

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| `+ - * / **` | Build algebra from variables, params and numbers | `3*m.x + 2*m.y`; `m.x**2`; `m.x*m.y` (nonlinear) |
| `<=`, `>=`, `==` | Turn expressions into constraint relations | `m.x + m.y <= 10` |
| `sum(... for ...)` | Adds many terms (Python built-in) | `sum(m.c[i] * m.x[i] for i in m.I)` |
| `pyo.quicksum(...)` | Faster sum for long linear expressions | `pyo.quicksum(m.c[i] * m.x[i] for i in m.I)` |
| `pyo.sum_product(a, b)` | Dot product of two identically indexed components | `pyo.sum_product(m.c, m.x)` = Σ c·x |
| `pyo.summation(x)` | Sum of all elements of a component | `pyo.summation(m.x)` |
| `pyo.Expression(expr=...)` | Named, reusable piece of algebra (not a variable) | `m.cost = pyo.Expression(expr=sum(...))` |
| `pyo.Expression(I, rule=f)` | Indexed named expressions | `m.cost_t = pyo.Expression(m.T, rule=lambda m, t: c[t]*m.P[t])` |
| `pyo.exp`, `pyo.log`, `pyo.log10`, `pyo.sqrt` | Exponential, logs, square root (work on variables) | `pyo.exp(-m.k * t)` |
| `pyo.sin`, `cos`, `tan`, `asin`, `acos`, `atan` | Trigonometric functions | `pyo.sin(m.theta)` |
| `pyo.sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | Hyperbolic functions | `pyo.tanh(m.z)` |
| `abs(x)` | Absolute value (non-smooth; prefer the linear trick) | `abs(m.x - 5)` |
| `pyo.Expr_if(IF=, THEN=, ELSE=)` | Conditional expression (non-smooth, weak solver support) | `pyo.Expr_if(IF=m.x >= 0, THEN=m.x, ELSE=0)` |
| `pyo.inequality(lo, expr, hi)` | Ranged relation lo ≤ expr ≤ hi | `pyo.inequality(3, sum(m.x[i] for i in m.I), 5)` |
| `(lo, expr, hi)` | Same ranged relation, tuple form | `pyo.Constraint(expr=(3, m.x + m.y, 5))` |
| `pyo.value(e)` | Evaluates any expression to a number | `pyo.value(2*m.x + m.y)` |
| `pyo.value(e, exception=False)` | Same, but returns None if a value is missing | safe checks |
| `e.polynomial_degree()` | 0 constant, 1 linear, 2 quadratic, None nonlinear | `(m.x*m.y).polynomial_degree()` → 2 |
| `identify_variables(e)` | Variables inside an expression | `from pyomo.core.expr import identify_variables` |

## Objectives

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| `pyo.Objective(expr=..., sense=...)` | The function to optimize | `m.obj = pyo.Objective(expr=sum(m.c[i]*m.x[i] for i in m.I), sense=pyo.maximize)` |
| `rule=f` | Objective built by a function | `def f(m): return sum(...)`; `pyo.Objective(rule=f)` |
| `pyo.minimize` / `pyo.maximize` | Direction (minimize is the default) | `sense=pyo.minimize` |
| `m.obj.sense` | Reads the direction | `m.obj.sense == pyo.maximize` |
| `pyo.ObjectiveList()` | Container of objectives added in a loop | `m.objs = pyo.ObjectiveList()`; `m.objs.add(expr, sense=pyo.minimize)` |
| `obj.deactivate()` / `obj.activate()` | Switches between several objectives (exactly one active when solving) | `m.cost.deactivate(); m.co2.activate()` |
| Weighted sum | Combines objectives with a mutable weight | `m.w = pyo.Param(initialize=0.5, mutable=True)`; `expr=m.w*f1 + (1-m.w)*f2` |
| ε-constraint | Optimizes one objective, bounds the other | `m.cap = pyo.Constraint(expr=f2 <= m.eps)` with `m.eps` mutable |

## Constraints

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| `pyo.Constraint(expr=...)` | One rule every solution must satisfy | `m.c = pyo.Constraint(expr=4*m.x + 3*m.y <= 240)` |
| `pyo.Constraint(I, rule=f)` | One constraint per index; the rule gets (model, index) | `pyo.Constraint(m.N, rule=lambda m, n: sum(...) >= m.req[n])` |
| `pyo.Constraint(I, J, rule=f)` | Two indices: the rule gets (model, i, j) | `pyo.Constraint(m.W, m.S, rule=lambda m, w, s: m.x[w, s] <= cap[w])` |
| `@m.Constraint(I)` | Decorator form; the function name becomes the constraint name | `@m.Constraint(m.S)` then `def meet(m, s): return ...` |
| `==` | Equality constraint | `m.x[1] + m.x[2] == 10` |
| `pyo.inequality(lo, e, hi)` / `(lo, e, hi)` | Ranged constraint | `pyo.Constraint(expr=(2, m.x - m.y, 4))` |
| `pyo.Constraint.Skip` | Returned from a rule: do not create this index | `if t == m.T.first(): return pyo.Constraint.Skip` |
| `pyo.Constraint.Feasible` / `Infeasible` | Always satisfied / marks the model infeasible | returned from a rule |
| `pyo.ConstraintList()` | Container filled with `.add()`, indexed 1, 2, 3... | `m.cuts = pyo.ConstraintList()`; `m.cuts.add(m.theta >= ...)` |
| `c.body` | Middle expression (the left-hand side) | `pyo.value(m.c.body)` |
| `c.lower` / `c.upper` | Bounds of the constraint (None if absent) | `m.c.upper` |
| `c.has_lb()` / `c.has_ub()` | True if a lower / upper bound exists | used in verification loops |
| `c.equality` | True for `==` constraints | `if m.c.equality: ...` |
| `c.expr` | Full relation, printable | `print(m.c.expr)` |
| `c.slack()` | Distance to the nearest bound | `m.c.slack()` |
| `c.lslack()` / `c.uslack()` | body − lower / upper − body | `m.res["oven"].uslack()` = unused capacity |
| `c.deactivate()` / `c.activate()` | Removes / restores a constraint | `m.cap["A"].deactivate()` |

## Solving

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| `pyo.SolverFactory(name)` | Creates a solver interface | `opt = pyo.SolverFactory("highs")` |
| `"highs"` / `"appsi_highs"` | Free LP/MILP/convex QP solver (`pip install highspy`); appsi = fast re-solves | `pyo.SolverFactory("appsi_highs")` |
| `"cbc"`, `"glpk"` | Free LP/MILP solvers (executables) | `pyo.SolverFactory("cbc")` |
| `"ipopt"` | Free nonlinear solver; finds local optima | `pyo.SolverFactory("ipopt")` |
| `"bonmin"`, `"couenne"`, `"scip"` | Free MINLP solvers; Couenne and SCIP find global optima | `pyo.SolverFactory("couenne")` |
| `"gurobi"`, `"cplex"`, `"xpress"`, `"mosek"`, `"baron"` | Commercial solvers (academic licences) | `pyo.SolverFactory("gurobi")` |
| `"gdpopt.loa"`, `"mindtpy"` | Decomposition algorithms in Pyomo for GDP / MINLP | `.solve(m, mip_solver="highs", nlp_solver="ipopt")` |
| `opt.available(exception_flag=False)` | True if Pyomo can find the solver | `if not opt.available(False): ...` |
| `opt.solve(m)` | Solves and loads the solution into the variables | `res = opt.solve(m)` |
| `tee=True` | Streams the solver log to the screen | `opt.solve(m, tee=True)` |
| `load_solutions=False` | Does not load values (check status first) | `opt.solve(m, load_solutions=False)` |
| `symbolic_solver_labels=True` | Uses your names in solver files | for debugging |
| `opt.options[key] = v` | Solver option for every later solve | `opt.options["time_limit"] = 300` |
| `solve(..., options={...})` | Options for one call only | `opt.solve(m, options={"mip_rel_gap": 0.01})` |
| Time limit option | HiGHS `time_limit`, CBC `sec`, Ipopt `max_cpu_time`, Gurobi `TimeLimit` | `opt.options["time_limit"] = 60` |
| MIP gap option | HiGHS `mip_rel_gap`, CBC `ratio`, Gurobi `MIPGap` | `opt.options["mip_rel_gap"] = 0.01` |
| Iteration limit | Ipopt `max_iter`, HiGHS `simplex_iteration_limit` | `opt.options["max_iter"] = 5000` |
| `res.solver.status` | Overall status: ok, warning, error, aborted | `print(res.solver.status)` |
| `res.solver.termination_condition` | Why the solver stopped | `print(res.solver.termination_condition)` |
| `pyo.TerminationCondition.X` | Values: `optimal`, `locallyOptimal`, `feasible`, `infeasible`, `unbounded`, `infeasibleOrUnbounded`, `maxTimeLimit`, `maxIterations`, `other`, `error` | `res.solver.termination_condition == pyo.TerminationCondition.optimal` |
| `pyo.check_optimal_termination(res)` | True / False for optimality | `if not pyo.check_optimal_termination(res): ...` |
| `pyo.assert_optimal_termination(res)` | Raises an error unless optimal | in experiment loops |
| Persistent solvers | Keep the model loaded; send only changes | `opt = pyo.SolverFactory("gurobi_persistent")`; `opt.set_instance(m)` |
| `m.write(file)` | Exports the model (.lp, .nl, .mps, .gms) | `m.write("m.lp", io_options={"symbolic_solver_labels": True})` |
| `pyo.SolverManagerFactory("neos")` | Solves remotely on the NEOS server (set `NEOS_EMAIL`) | `pyo.SolverManagerFactory("neos").solve(m, opt="cplex")` |

## Results, duals and suffixes

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| `pyo.value(m.x[i])` | Value of one variable after solving | `pyo.value(m.x["a"])` |
| `{i: pyo.value(m.x[i]) for i in m.I}` | Values over an index | dict comprehension |
| `[i for i in m.I if pyo.value(m.y[i]) > 0.5]` | Selected binaries (use > 0.5, not == 1) | chosen items |
| `m.x.extract_values()` | Dict {index: value} for a whole family | `pd.Series(m.x.extract_values()).unstack()` |
| `pyo.value(m.obj)` | Optimal objective value | `print(pyo.value(m.obj))` |
| `pyo.Suffix(direction=...)` | Attaches extra information to components | `m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)` |
| `pyo.Suffix.IMPORT` | Receives information from the solver | duals, reduced costs |
| `pyo.Suffix.EXPORT` | Sends information to the solver | priorities, warm starts |
| `pyo.Suffix.LOCAL` | Your own metadata (used by parmest) | `m.tags = pyo.Suffix(direction=pyo.Suffix.LOCAL)` |
| `m.dual[c]` | Shadow price of constraint c (declare `m.dual` before solving; LPs) | `m.dual[m.capacity["oven"]]` |
| `m.rc[x]` | Reduced cost of variable x (declare `m.rc`) | `m.rc[m.make["cake"]]` |
| `m.slack[c]` | Constraint slack from the solver (declare `m.slack`) | `m.slack = pyo.Suffix(direction=pyo.Suffix.IMPORT)` |
| Duals of a MILP | Fix the integers, re-solve the LP, then read duals | `pyo.TransformationFactory("core.fix_discrete").apply_to(m)` |
| Save values | Dump all variable values to JSON | `{v.name: pyo.value(v) for v in m.component_data_objects(pyo.Var)}` |

Dual sign rule: a dual is the change in the optimal objective per unit increase in the right-hand side. For maximization, a binding ≤ constraint has a positive dual; for minimization, it has a dual ≤ 0.

## Data input

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| Set data | A list, tuple, range or dict keys | `pyo.Set(initialize=["a", "b"])` |
| 1-D Param data | Dict `{i: value}` | `{"a": 4, "b": 7}` |
| 2-D Param data | Dict with tuple keys `{(i, j): value}` | `{("P1", "D1"): 2.0}` |
| Indexed Set data | Dict `{i: [members]}` | `{"a": ["b", "c"]}` |
| `df.set_index(k)[col].to_dict()` | pandas column → 1-D Param data | `cap.set_index("plant")["cap"].to_dict()` |
| `df.set_index([a, b])[col].to_dict()` | pandas column → 2-D Param data | `lanes.set_index(["plant", "dc"])["cost"].to_dict()` |
| `list(df[[a, b]].itertuples(index=False, name=None))` | pandas columns → sparse 2-D Set | `pyo.Set(initialize=..., dimen=2)` |
| `pd.read_csv` / `pd.read_excel` | Read data files before building the model | `df = pd.read_excel("data.xlsx", sheet_name="lanes")` |
| NumPy arrays | Use 0-based RangeSets and convert scalars | `pyo.RangeSet(0, n - 1)`; `float(C[i, j])` |
| `m.create_instance("file.dat")` | AbstractModel data from an AMPL-style `.dat` file | `set F := oats milk ;` `param cost := oats 0.3 milk 0.25 ;` |
| `m.create_instance({None: {...}})` | AbstractModel data from a Python dict | `{None: {"F": {None: ["oats"]}, "cost": {"oats": 0.3}}}` |
| `pyo.DataPortal()` | Loads AbstractModel data from CSV, Excel, JSON | `data.load(filename="foods.csv", select=("food", "cost"), param=m.cost, index=m.F)` |

## Modeling patterns

These are structures rather than single keywords: how to write common logic as constraints.

| Pattern | Meaning | Structure |
| --- | --- | --- |
| Big-M switch | x may be positive only if binary y = 1 | `m.x[t] <= M * m.y[t]` (smallest valid M) |
| Fixed charge | Pay F once if any activity happens | cost `F*y + c*x` with `x <= U*y` |
| Either-or | At least one of two constraints holds | `g1 <= b1 + M*(1 - z)`; `g2 <= b2 + M*z` |
| Exactly one / at most k | Selection limits | `sum(m.y[i] for i in m.I) == 1`; `<= k` |
| If a then b | Implication between binaries | `m.a <= m.b` |
| Not both | Mutual exclusion | `m.a + m.b <= 1` |
| c = a AND b | Logical and | `c <= a`, `c <= b`, `c >= a + b - 1` |
| c = a OR b | Logical or | `c >= a`, `c >= b`, `c <= a + b` |
| Absolute value | t equals <code>&#124;e&#124;</code> when minimizing t | `t >= e`, `t >= -e`, minimize `t` |
| Minimax | Minimize the largest of several expressions | `z >= f_k` for all k, minimize `z` |
| Binary × continuous | w = y·x exactly, 0 ≤ x ≤ U | `w <= U*y`, `w <= x`, `w >= x - U*(1 - y)`, `w >= 0` |
| Binary × binary | w = a·b | same as AND above |
| McCormick envelope | Convex relaxation of w = x·y on a box | four linear inequalities from the bounds of x and y |
| Ratio constraint | (Σ a·x) / (Σ x) ≥ r with positive denominator | `sum(a[i]*m.x[i]) >= r * sum(m.x[i])` |
| Soft constraint | Allow violation at a penalty | add slack `s >= 0` to the constraint, add `P*s` to the objective |
| Symmetry breaking | Remove equivalent solutions of identical objects | `m.y[b] >= m.y[b + 1]` |
| Inventory balance | Link consecutive periods | `m.I[t] == m.I[m.T.prev(t)] + m.P[t] - d[t]` |
| Flow conservation | Out − in = supply at each node | `sum(m.f[n, j] for j in out[n]) - sum(m.f[i, n] for i in inn[n]) == b[n]` |

## Logic, piecewise and SOS

GDP components come from `from pyomo.gdp import Disjunct, Disjunction`.

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| `Disjunct()` | Block of constraints enforced only if selected | `m.small = Disjunct()`; `m.small.c = pyo.Constraint(expr=m.x <= 10)` |
| `Disjunct(I, rule=f)` | Indexed disjuncts; the rule gets (block, indices) | `@m.Disjunct(m.P, [0, 1])` then `def order(d, i, k): d.c = pyo.Constraint(...)` |
| `d.indicator_var` | Boolean that is True when the disjunct is selected | `pyo.value(m.small.indicator_var)` |
| `Disjunction(expr=[d1, d2])` | Exactly one of the disjuncts holds | `m.size = Disjunction(expr=[m.small, m.large])` |
| `Disjunction(expr=[[c1], [c2]])` | Shortcut: lists of constraints become disjuncts | `Disjunction(expr=[[m.x <= 10], [m.x >= 50]])` |
| `Disjunction(I, rule=f)` | Indexed disjunctions | `Disjunction(m.P, rule=lambda m, i, j: [[...], [...]])` |
| `xor=False` | At least one instead of exactly one | `Disjunction(expr=[...], xor=False)` |
| `pyo.LogicalConstraint(expr=...)` | Logical rule between Boolean variables | `pyo.LogicalConstraint(expr=m.Y[1].implies(m.Y[2]))` |
| `implies`, `land`, `lor`, `lnot`, `xor`, `equivalent` | Logic operators | `pyo.implies(Y1, Y2)`; `pyo.land(Y1, Y2)`; `~Y1` |
| `exactly`, `atleast`, `atmost` | Cardinality over Booleans | `pyo.exactly(1, m.Y)` |
| `TransformationFactory("gdp.bigm")` | Rewrites disjunctions as big-M MILP (needs bounded variables) | `pyo.TransformationFactory("gdp.bigm").apply_to(m)` |
| `TransformationFactory("gdp.hull")` | Tighter, larger reformulation | `pyo.TransformationFactory("gdp.hull").apply_to(m)` |
| `TransformationFactory("core.logical_to_linear")` | Turns logical constraints into linear constraints over binaries | `.apply_to(m)` |
| `pyo.Piecewise(y, x, ...)` | y = f(x) given by breakpoints | `pyo.Piecewise(m.y, m.x, pw_pts=[0, 10, 20], f_rule=[0, 50, 80], pw_constr_type="EQ", pw_repn="SOS2")` |
| `pyo.Piecewise(I, y, x, ...)` | One curve per index | `pw_pts={s: [...]}`, `f_rule=lambda m, s, x: ...` |
| `pw_constr_type` | `"EQ"` y = f(x), `"LB"` y ≥ f(x), `"UB"` y ≤ f(x) | LB with convex f when minimizing needs no binaries |
| `pw_repn` | Encoding: `"SOS2"`, `"INC"`, `"DCC"`, `"DLOG"`, `"LOG"`, `"BIGM_BIN"`, `"CC"` | `"INC"` works with any MILP solver |
| `pyo.SOSConstraint(var=..., sos=1 or 2)` | At most one (SOS1) or two adjacent (SOS2) variables nonzero | `m.sos = pyo.SOSConstraint(var=m.lam, sos=2)` |

## Dynamics and units

Differential-equation components come from `from pyomo.dae import ContinuousSet, DerivativeVar`.

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| `ContinuousSet(bounds=(a, b))` | Continuous domain such as time | `m.t = ContinuousSet(bounds=(0, 10))` |
| `pyo.Var(m.t)` | A variable that is a function of time | `m.x = pyo.Var(m.t, bounds=(0, 1))` |
| `DerivativeVar(x, wrt=t)` | dx/dt, linked to x by discretization | `m.dx = DerivativeVar(m.x, wrt=m.t)` |
| `DerivativeVar(x, wrt=(t, t))` | Second derivative | `m.d2x = DerivativeVar(m.x, wrt=(m.t, m.t))` |
| ODE as constraint | Write the equation at every time point | `pyo.Constraint(m.t, rule=lambda m, t: m.dx[t] == -k * m.x[t])` |
| Initial condition | Fix the state at t = 0 | `m.x[0].fix(1.0)` |
| `TransformationFactory("dae.finite_difference")` | Discretizes with finite differences | `.apply_to(m, wrt=m.t, nfe=100, scheme="BACKWARD")` |
| `TransformationFactory("dae.collocation")` | Discretizes with collocation (more accurate) | `.apply_to(m, wrt=m.t, nfe=20, ncp=3, scheme="LAGRANGE-RADAU")` |
| `reduce_collocation_points` | Makes a control piecewise-constant | `disc.reduce_collocation_points(m, var=m.u, ncp=1, contset=m.t)` |
| `pyomo.dae.Integral` | Integral over a ContinuousSet (or use an extra state whose derivative is the integrand) | `from pyomo.dae import Integral` |
| `from pyomo.environ import units as u` | Physical units | `m.P = pyo.Var(units=u.kW)` |
| `assert_units_consistent(m)` | Checks that units match everywhere | `from pyomo.util.check_units import assert_units_consistent` |

## Transformations and utilities

| Syntax | Meaning | Structure / example |
| --- | --- | --- |
| `pyo.TransformationFactory(name).apply_to(m)` | Rewrites a model in place | `pyo.TransformationFactory("gdp.hull").apply_to(m)` |
| `.create_using(m)` | Same, but returns a transformed copy | `m2 = pyo.TransformationFactory("core.relax_integer_vars").create_using(m)` |
| `"core.relax_integer_vars"` | Makes integer variables continuous (LP relaxation) | bound checks |
| `"core.fix_discrete"` | Fixes integer variables at their current values | duals of a MILP |
| `"contrib.deactivate_trivial_constraints"` | Removes constraints with no variables left | after fixing |
| `"contrib.detect_fixed_vars"` | Fixes variables whose bounds are equal | cleanup |
| `"core.scale_model"` | Applies `scaling_factor` suffix values | numerical trouble |
| `log_infeasible_constraints(m)` | Logs constraints violated at the current point | `from pyomo.util.infeasible import log_infeasible_constraints` |
| `log_infeasible_bounds(m)` | Logs violated variable bounds | same module |
| `write_iis(m, file, solver=...)` | Writes an irreducible infeasible subsystem (commercial solvers) | `from pyomo.contrib.iis import write_iis` |
| `compute_infeasibility_explanation(m, solver)` | Finds a minimal conflicting set with open-source solvers | `from pyomo.contrib.iis import compute_infeasibility_explanation` |
| `report_timing()` | Prints how long each model-building step takes | `from pyomo.common.timing import report_timing` |
| `pyomo.__version__` | Pyomo version for reporting | `import pyomo; print(pyomo.__version__)` |

## What not to write on variables

Variable values are unknown while the model is built, so Python logic cannot act on them. Logic on data and indices is fine.

| Don't write | Why it fails | Write instead |
| --- | --- | --- |
| `if m.x > 3:` | The truth value of an expression is undefined | binary + big-M, or a Disjunction |
| `max(m.x, m.y)` / `min(...)` | Python compares objects, not values | auxiliary z with `z >= m.x`, `z >= m.y` |
| `3 <= expr <= 5` | Chained comparison does not work | `pyo.inequality(3, expr, 5)` |
| `math.exp(m.x)`, `np.log(m.x)` | These need numbers | `pyo.exp(m.x)`, `pyo.log(m.x)` |
| `round(m.x)`, `int(m.x)` | Not algebraic | declare the variable with `within=pyo.Integers` |
| `rule=f()` | Calls the function too early | `rule=f` |
| A rule returning `True` / `False` | Trivial constraint error | `return pyo.Constraint.Skip` |
| Changing a plain number and re-solving | The number is baked into the model | make it `pyo.Param(mutable=True)` |
