id: appA
kind: appendix
num: A
title: Pyomo Cheat Sheet
lede: The syntax you reach for most often, on one page.
---
<div class="cheat">

<div class="cheat-card" markdown="1">

<h4>Setup & model</h4>
```python
import pyomo.environ as pyo
m = pyo.ConcreteModel()
m.b = pyo.Block(m.S, rule=f)      # sub-models
m2 = m.clone()                    # deep copy
```
</div>

<div class="cheat-card" markdown="1">

<h4>Sets</h4>
```python
m.I = pyo.Set(initialize=[...])
m.T = pyo.RangeSet(1, 24)         # 1..24
m.A = pyo.Set(initialize=arcs, dimen=2)
m.T.first(); m.T.next(t); m.T.prev(t)
m.I | m.J;  m.I & m.J;  m.I * m.J
```
</div>

<div class="cheat-card" markdown="1">

<h4>Parameters</h4>
```python
m.c = pyo.Param(m.I, initialize=dict_)
m.d = pyo.Param(m.I, m.J, initialize={(i,j): v}, default=0)
m.r = pyo.Param(initialize=5, mutable=True)
m.r = 7                           # update mutable
```
</div>

<div class="cheat-card" markdown="1">

<h4>Variables</h4>
```python
m.x = pyo.Var(m.I, within=pyo.NonNegativeReals,
              bounds=(0, 10), initialize=1)
m.y = pyo.Var(m.I, within=pyo.Binary)
m.x[i].fix(3); m.x[i].unfix()
m.x[i].setlb(0); m.x[i].setub(5)
```
</div>

<div class="cheat-card" markdown="1">

<h4>Objective</h4>
```python
m.obj = pyo.Objective(expr=sum(m.c[i]*m.x[i] for i in m.I),
                      sense=pyo.maximize)
m.obj.deactivate()
```
</div>

<div class="cheat-card" markdown="1">

<h4>Constraints</h4>
```python
m.c1 = pyo.Constraint(expr=m.x[1] + m.x[2] <= 10)
m.c2 = pyo.Constraint(m.I, rule=lambda m, i: m.x[i] >= m.d[i])
@m.Constraint(m.J)
def c3(m, j): return ...
return pyo.Constraint.Skip        # inside a rule
m.cuts = pyo.ConstraintList(); m.cuts.add(expr)
pyo.inequality(lo, expr, hi)      # ranged
```
</div>

<div class="cheat-card" markdown="1">

<h4>Expressions & functions</h4>
```python
m.e = pyo.Expression(m.T, rule=lambda m, t: ...)
pyo.quicksum(...); pyo.sum_product(m.c, m.x)
pyo.exp, pyo.log, pyo.sqrt, pyo.sin
pyo.value(any_expression)
```
</div>

<div class="cheat-card" markdown="1">

<h4>Solve</h4>
```python
opt = pyo.SolverFactory("highs")   # ipopt, cbc, gurobi...
opt.options["time_limit"] = 60
res = opt.solve(m, tee=True)
res.solver.termination_condition
pyo.assert_optimal_termination(res)
```
</div>

<div class="cheat-card" markdown="1">

<h4>Results</h4>
```python
pyo.value(m.x[i]); m.x.extract_values()
m.display(); m.pprint()
m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
m.dual[m.c1]                      # shadow price
for v in m.component_data_objects(pyo.Var): ...
```
</div>

<div class="cheat-card" markdown="1">

<h4>Logic & piecewise</h4>
```python
from pyomo.gdp import Disjunct, Disjunction
m.d = Disjunction(expr=[[c_a], [c_b]])
pyo.TransformationFactory("gdp.bigm").apply_to(m)
m.pw = pyo.Piecewise(m.y, m.x, pw_pts=pts,
        f_rule=vals, pw_constr_type="EQ", pw_repn="INC")
```
</div>

<div class="cheat-card" markdown="1">

<h4>Dynamics</h4>
```python
from pyomo.dae import ContinuousSet, DerivativeVar
m.t = ContinuousSet(bounds=(0, 10))
m.x = pyo.Var(m.t); m.dx = DerivativeVar(m.x, wrt=m.t)
pyo.TransformationFactory("dae.collocation").apply_to(
    m, wrt=m.t, nfe=20, ncp=3)
```
</div>

<div class="cheat-card" markdown="1">

<h4>Data</h4>
```python
df.set_index("k")["col"].to_dict()            # 1-D Param
df.set_index(["a","b"])["col"].to_dict()      # 2-D Param
list(df[["a","b"]].itertuples(index=False, name=None))  # 2-D Set
```
</div>

</div>

===
id: appB
kind: appendix
num: C
title: Error Messages and Fixes
lede: When you are stuck: find the message you see, its usual cause and the fix.
---
## Build-time errors (Python raises an exception)

| Message (abridged) | Usual cause | Fix |
|---|---|---|
| `No executable found for solver 'X'` / `solver X is not available` | the solver is not installed or not on PATH | install it (Chapter 2); check with `SolverFactory("X").available()` |
| `KeyError: "Index 'k' is not valid for indexed component 'x'"` | using an index not in the set (typo, 0- vs 1-based, wrong data type) | print `list(m.I)`; check `RangeSet(N)` starts at 1; check strings vs ints |
| `TypeError: <lambda>() takes 2 positional arguments but 3 were given` | rule arguments do not match the index dimension | a rule indexed by a 2-D set receives `(m, i, j)`; by two sets also `(m, i, j)` |
| `TypeError: ... rule() missing 1 required positional argument` | wrote `rule=f()` or indexed set mismatch | pass `rule=f` (no parentheses); check index sets |
| `PyomoException: Cannot convert non-constant Pyomo expression to bool` | `if`, `and`, `or`, `max`, `min`, chained `a <= x <= b` on variables | use binaries/GDP (Ch. 14–15); use `pyo.inequality` for ranges |
| `Constraint '...' does not have a proper value / has a trivial Boolean value` | rule returned `True`/`False` (no variables in the expression) | return `pyo.Constraint.Skip` for that index |
| `Attempting to declare a block component using the name of a reserved attribute` | component named `load`, `name`, `solve`, `model`, `clone`, `write`… | rename the component (H02) |
| `Implicitly replacing the Component attribute ...` (warning) | assigned two components to the same name | use unique names or `del_component` first |
| `ValueError: No value for uninitialized NumericValue object x` | `pyo.value(x)` before solving / after a failed solve | solve first, check the termination condition, or set initial values |
| `TypeError: must be real number, not ScalarVar` / `math domain error` | `math.exp`, `np.log`… on a Pyomo variable | use `pyo.exp`, `pyo.log`, `pyo.sqrt` |
| `Cannot apply a Set operator to a non-Set` / dimen errors | building sets of tuples without `dimen=2`, or mixing types | add `dimen=`; make sure all members are tuples of the same length |
| `Params with no default require a value` / `Index ... is not valid for Param` | sparse data without `default` | add `default=0` or initialize all indices |
| `Setting a value for a non-mutable Param` | assigning to an immutable Param | declare it with `mutable=True` |
| `GDP(BigM): Cannot estimate M for unbounded variables` | variables in disjuncts lack bounds | add bounds, or pass `bigM=` to the transformation |

## Solve-time problems (reported in the results)

| Symptom | Usual cause | Fix |
|---|---|---|
| `termination_condition: infeasible` | contradictory constraints or data | follow the infeasibility checklist in Chapter 16: check data, add slacks, deactivate groups, compute an IIS |
| `unbounded` | missing bound or constraint (e.g., a free variable with negative cost) | add bounds; check variable domains (`NonNegativeReals`) |
| `infeasibleOrUnbounded` | presolve could not decide | add generous bounds to all variables and re-solve |
| `maxTimeLimit` with large gap | weak formulation or very hard instance | tighten big-M, add valid inequalities and symmetry breaking, give a warm start, or use a stronger solver |
| Ipopt: `Converged to a locally infeasible point` | bad starting point, or the problem really is infeasible | give realistic initial values for **all** variables (H07); check bounds; try several starts |
| Ipopt: `Restoration phase failed` / `Maximum iterations exceeded` | poor scaling, functions undefined at the iterate | scale units; bound arguments of log/sqrt away from 0; raise `max_iter` |
| Ipopt: `Too few degrees of freedom` | more equality constraints than free variables | check for redundant equations or over-fixed variables |
| Results look "almost" right: 0.999999, −1e-12 | floating-point tolerances | round when reporting; compare binaries with `> 0.5` |
| Values did not change after re-solving | changed a plain Python number, not a mutable Param | make the data a `Param(mutable=True)` and assign to it |
| Duals are `None` or missing | no `dual` Suffix declared before solving, or a MILP | declare `m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)` before `solve`; for MILPs, fix integers and re-solve |
| Different local optima on each run | nonconvex model + local solver | multi-start, or use a global solver (Couenne, BARON, SCIP), as in H09 |

## Debugging habits that save hours
- Build and solve the **smallest possible instance** first; print `m.pprint()` and read it.
- Write the model to a readable file: `m.write("m.lp", io_options={"symbolic_solver_labels": True})`.
- Check **units and magnitudes** of data before blaming the solver.
- Change one thing at a time, and keep a working version under version control.

===
id: appC
kind: appendix
num: D
title: Solver Guide
lede: Which solver to use for which model, and how to install the free ones.
---
## Choosing a solver

| Your model has… | Recommended free solver | Strong commercial alternatives |
|---|---|---|
| continuous variables, linear | HiGHS (`"highs"`) | Gurobi, CPLEX, Xpress |
| integer/binary variables, linear | HiGHS, CBC, SCIP | Gurobi, CPLEX, Xpress |
| quadratic objective, convex, continuous | Ipopt, HiGHS (convex QP) | Gurobi, Mosek, CPLEX |
| smooth nonlinear, continuous | Ipopt (local) | Knitro, CONOPT |
| nonlinear, nonconvex, need a global optimum | Couenne, SCIP | BARON, Gurobi (nonconvex QCP), Octeract |
| integers + nonlinear (MINLP) | Bonmin (convex), Couenne / SCIP (global), MindtPy | BARON, Knitro, Gurobi (for quadratic) |
| logical disjunctions | `gdp.bigm`/`gdp.hull` + any MILP/MINLP solver, or GDPopt | same, with a commercial back-end |
| differential equations | pyomo.dae discretization + Ipopt | + Knitro / CONOPT |
| scenarios / uncertainty | extensive form + the above, or mpi-sppy | same |

## Installation summary

| Solver | pip | conda-forge | IDAES `get-extensions` |
|---|---|---|---|
| HiGHS | `pip install highspy` | `highspy` | – |
| Ipopt | – (use conda or IDAES) | `ipopt` | yes |
| CBC | – | `coincbc` | yes |
| GLPK | – | `glpk` | – |
| Bonmin / Couenne | – | `coin-or-bonmin`, `coin-or-couenne` (Linux/macOS) | yes |
| SCIP | `pip install pyscipopt` (library) | `scip` | – |
| Gurobi | `pip install gurobipy` (licence needed) | `gurobi` | – |

## Free remote option: NEOS
The NEOS Server runs many commercial and free solvers remotely at no cost. Pyomo can submit models to it: set the environment variable `NEOS_EMAIL` to your email address, then use `pyo.SolverManagerFactory("neos").solve(model, opt="cplex")`. Useful when you need a solver you cannot install. Do not send confidential data.

===
id: glossary
kind: appendix
num: E
title: Glossary
lede: Definitions of the optimization and Pyomo terms used in this book.
---
<dl class="glossary">
<dt>Abstract model</dt><dd>A Pyomo model declared without data; a concrete <em>instance</em> is created later with <code>create_instance</code>.</dd>
<dt>Active constraint</dt><dd>See <em>binding constraint</em>. In Pyomo, "active" also means "not deactivated".</dd>
<dt>Algebraic modeling language (AML)</dt><dd>A language for writing optimization models in mathematical form, separate from solver algorithms. Examples: Pyomo, AMPL, GAMS, JuMP.</dd>
<dt>Alternative optima</dt><dd>Different solutions with the same optimal objective value.</dd>
<dt>Big-M</dt><dd>A large constant used with a binary variable to switch a constraint on or off. Smaller valid values give tighter models.</dd>
<dt>Bilinear term</dt><dd>A product of two variables, x·y; makes a model nonconvex.</dd>
<dt>Binary variable</dt><dd>A variable restricted to 0 or 1; models yes/no decisions.</dd>
<dt>Binding constraint</dt><dd>A constraint that holds with equality at the solution (zero slack).</dd>
<dt>Block</dt><dd>A Pyomo container of components inside a model; can be indexed to create repeated sub-models.</dd>
<dt>Bound (on the optimum)</dt><dd>A value the optimal objective cannot beat, often from a relaxation; used to measure the optimality gap.</dd>
<dt>Branch-and-bound</dt><dd>The algorithm behind MILP solvers: it solves relaxations and splits on fractional integer variables, pruning branches whose bounds cannot beat the incumbent.</dd>
<dt>Component</dt><dd>Any modeling object attached to a Pyomo model: Set, Param, Var, Objective, Constraint, Expression, Block, Suffix.</dd>
<dt>Concrete model</dt><dd>A Pyomo model whose components are built immediately with data available now.</dd>
<dt>Constraint</dt><dd>A rule (equality or inequality) that every feasible solution must satisfy.</dd>
<dt>Convex problem</dt><dd>A problem with a convex feasible region and a convex objective (when minimizing); every local optimum is global.</dd>
<dt>Cutting plane / cut</dt><dd>An inequality added to remove fractional or infeasible points without removing valid solutions.</dd>
<dt>Decision variable</dt><dd>A quantity the optimizer chooses.</dd>
<dt>Decomposition</dt><dd>Splitting a large problem into smaller ones solved iteratively (Benders, Lagrangian, progressive hedging).</dd>
<dt>Disjunction</dt><dd>A logical "or" between groups of constraints; at least (or exactly) one group must hold.</dd>
<dt>Dual / dual value / shadow price</dt><dd>For each constraint of an LP, the rate of change of the optimal objective per unit change in its right-hand side.</dd>
<dt>Efficient (Pareto) frontier</dt><dd>The set of solutions where no objective can improve without another getting worse.</dd>
<dt>EVPI</dt><dd>Expected Value of Perfect Information: how much better one could do, on average, knowing the uncertain outcome in advance.</dd>
<dt>Expression</dt><dd>A symbolic combination of variables, parameters and numbers. In Pyomo also a named, reusable component.</dd>
<dt>Extensive form</dt><dd>A stochastic program written as one large deterministic model containing all scenarios.</dd>
<dt>Feasible region</dt><dd>The set of all solutions satisfying every constraint.</dd>
<dt>First-stage decision</dt><dd>In stochastic programming, a decision made before uncertainty is revealed; it must be the same in all scenarios.</dd>
<dt>Fixed variable</dt><dd>A variable held at a constant value with <code>fix()</code>; the solver treats it as data.</dd>
<dt>GDP</dt><dd>Generalized Disjunctive Programming: modeling with continuous variables, Boolean variables and disjunctions of constraints.</dd>
<dt>Global optimum</dt><dd>The best solution over the entire feasible region.</dd>
<dt>Heuristic</dt><dd>A method that finds good solutions quickly without proving optimality.</dd>
<dt>Hull reformulation</dt><dd>A GDP reformulation that disaggregates variables per disjunct; tighter but larger than big-M.</dd>
<dt>IIS</dt><dd>Irreducible Infeasible Subsystem: a minimal set of constraints that together are infeasible.</dd>
<dt>Incumbent</dt><dd>The best feasible solution found so far during a search.</dd>
<dt>Index / index set</dt><dd>The labels over which a family of components is defined, e.g. products or time periods.</dd>
<dt>Infeasible</dt><dd>Having no solution that satisfies all constraints.</dd>
<dt>Initial value / warm start</dt><dd>Starting values given to a solver; crucial for nonlinear solvers.</dd>
<dt>Integer program (IP / MILP)</dt><dd>An optimization problem with integer-restricted variables and linear objective and constraints (MILP if some variables are continuous).</dd>
<dt>Interior-point method</dt><dd>An algorithm that moves through the interior of the feasible region (used by Ipopt and many LP solvers).</dd>
<dt>Linear program (LP)</dt><dd>An optimization problem with continuous variables and linear objective and constraints.</dd>
<dt>Linearization</dt><dd>Rewriting a nonlinear or logical relationship as equivalent (or approximate) linear constraints.</dd>
<dt>Local optimum</dt><dd>A solution better than all nearby feasible solutions.</dd>
<dt>McCormick envelope</dt><dd>Four linear inequalities giving the convex relaxation of a bilinear term over a box.</dd>
<dt>MINLP</dt><dd>Mixed-Integer Nonlinear Program: integer variables plus nonlinear functions.</dd>
<dt>Mutable parameter</dt><dd>A Pyomo Param whose value can change after model construction, updating all expressions that use it.</dd>
<dt>NLP</dt><dd>Nonlinear Program with continuous variables.</dd>
<dt>Non-anticipativity</dt><dd>The requirement that decisions cannot depend on information not yet revealed; first-stage decisions are equal across scenarios.</dd>
<dt>Objective function</dt><dd>The quantity to minimize or maximize.</dd>
<dt>Optimality gap</dt><dd>The relative difference between the incumbent and the best bound; 0% means proven optimal.</dd>
<dt>Parameter</dt><dd>Fixed input data of a model.</dd>
<dt>Piecewise-linear function</dt><dd>A function made of straight segments between breakpoints.</dd>
<dt>Presolve</dt><dd>The solver's preprocessing that simplifies the model before the main algorithm.</dd>
<dt>Progressive hedging</dt><dd>A scenario decomposition algorithm for stochastic programs that iteratively forces scenario solutions to agree.</dd>
<dt>Quadratic program (QP)</dt><dd>A problem with a quadratic objective and linear constraints.</dd>
<dt>Recourse</dt><dd>Second-stage decisions that adapt after uncertainty is revealed.</dd>
<dt>Reduced cost</dt><dd>For a variable in an LP, how much its objective coefficient must improve before it becomes worth using.</dd>
<dt>Relaxation</dt><dd>A version of a problem with some constraints removed or loosened; its optimum bounds the original.</dd>
<dt>Robust optimization</dt><dd>Optimizing so that constraints hold for all parameter values in an uncertainty set.</dd>
<dt>Rule</dt><dd>A Python function that Pyomo calls to build each element of an indexed component.</dd>
<dt>Scenario</dt><dd>One possible realization of uncertain data, with a probability.</dd>
<dt>Sensitivity analysis</dt><dd>Studying how the optimal solution changes when data changes.</dd>
<dt>Set</dt><dd>In Pyomo, a collection of index values used to define indexed components.</dd>
<dt>Simplex method</dt><dd>The classic LP algorithm that moves between vertices of the feasible region.</dd>
<dt>Slack</dt><dd>The unused amount in an inequality constraint at a solution.</dd>
<dt>Soft constraint</dt><dd>A constraint that may be violated at a penalty in the objective.</dd>
<dt>SOS1 / SOS2</dt><dd>Special Ordered Sets: at most one (SOS1) or two adjacent (SOS2) variables in an ordered set may be nonzero.</dd>
<dt>Solver</dt><dd>Software implementing algorithms that solve optimization models (HiGHS, Ipopt, Gurobi…).</dd>
<dt>Stochastic programming</dt><dd>Optimization with uncertain data represented by scenarios and probabilities.</dd>
<dt>Suffix</dt><dd>A Pyomo component attaching extra data to components, such as duals imported from a solver.</dd>
<dt>Surrogate model</dt><dd>A fast approximate model (often ML) standing in for an expensive simulation or process.</dd>
<dt>Symmetry breaking</dt><dd>Constraints that remove equivalent solutions arising from identical objects.</dd>
<dt>Termination condition</dt><dd>The solver's reason for stopping: optimal, infeasible, time limit, etc.</dd>
<dt>Tight formulation</dt><dd>A formulation whose relaxation closely approximates the integer feasible set; solves faster.</dd>
<dt>Transformation</dt><dd>A Pyomo operation that rewrites a model (relax integers, reformulate disjunctions, discretize ODEs).</dd>
<dt>Trust region</dt><dd>In constraint learning, a restriction keeping decisions where the ML model was trained (e.g., the convex hull of the data).</dd>
<dt>Unbounded</dt><dd>A problem whose objective can improve without limit.</dd>
<dt>Valid inequality</dt><dd>A constraint satisfied by all integer-feasible solutions that may cut off fractional ones.</dd>
<dt>VSS</dt><dd>Value of the Stochastic Solution: the benefit of solving the stochastic program instead of planning for average values.</dd>
</dl>

===
id: references
kind: appendix
num: F
title: References and Further Reading
lede: The papers revisited in Part VI, Pyomo's core references, and where to go next.
---
## Research papers revisited in Part VI
<ol class="refs">
<li>Ceccon, F., Jalving, J., Haddad, J., Thebelt, A., Tsay, C., Laird, C. D., &amp; Misener, R. (2022). OMLT: Optimization &amp; Machine Learning Toolkit. <em>Journal of Machine Learning Research</em>, 23(349), 1–8. <a href="https://jmlr.org/papers/v23/22-0277.html">jmlr.org/papers/v23/22-0277.html</a> (Example R01)</li>
<li>Maragno, D., Wiberg, H., Bertsimas, D., Birbil, Ş. İ., den Hertog, D., &amp; Fajemisin, A. O. (2025). Mixed-Integer Optimization with Constraint Learning. <em>Operations Research</em>, 73(2), 1011–1028. <a href="https://arxiv.org/abs/2111.04469">arXiv:2111.04469</a> (Example R02)</li>
<li>Tang, B., &amp; Khalil, E. B. (2024). PyEPO: A PyTorch-based end-to-end predict-then-optimize library for linear and integer programming. <em>Mathematical Programming Computation</em>. <a href="https://arxiv.org/abs/2206.14234">arXiv:2206.14234</a> (Example R03)</li>
<li>Knueven, B., Mildebrath, D., Muir, C., Siirola, J. D., Watson, J.-P., &amp; Woodruff, D. L. (2023). A parallel hub-and-spoke system for large-scale scenario-based optimization under uncertainty. <em>Mathematical Programming Computation</em>. <a href="https://github.com/Pyomo/mpi-sppy">github.com/Pyomo/mpi-sppy</a> (Example R04)</li>
<li>Klise, K. A., Nicholson, B. L., Staid, A., &amp; Woodruff, D. L. (2019). Parmest: Parameter Estimation Via Pyomo. <em>Computer Aided Chemical Engineering</em> (FOCAPD 2019). <a href="https://www.osti.gov/servlets/purl/1761797">osti.gov/servlets/purl/1761797</a> (Example R05)</li>
<li>Chen, Q., Johnson, E. S., Bernal, D. E., Valentin, R., Kale, S., Bates, J., Siirola, J. D., &amp; Grossmann, I. E. (2022). Pyomo.GDP: an ecosystem for logic based modeling and optimization development. <em>Optimization and Engineering</em>, 23, 607–642. <a href="https://link.springer.com/10.1007/s11081-021-09601-7">doi:10.1007/s11081-021-09601-7</a> (Example R06)</li>
<li>Cramer, E., Paeleke, L., Mitsos, A., &amp; Dahmen, M. (2022). Normalizing flow-based day-ahead wind power scenario generation for profitable and reliable delivery commitments by wind farm operators. <em>Computers &amp; Chemical Engineering</em>, 166, 107923. <a href="https://arxiv.org/abs/2204.02242">arXiv:2204.02242</a> (Example R07)</li>
<li>Schade, C., &amp; Egging-Bratseth, R. (2024). Battery degradation: Impact on economic dispatch. <em>Energy Storage</em>, 6(2), e588. <a href="https://onlinelibrary.wiley.com/doi/full/10.1002/est2.588">doi:10.1002/est2.588</a> (Example R08)</li>
<li>Day Ahead Optimal Dispatch Schedule in a Smart Grid Containing Distributed Energy Resources and Electric Vehicles (2021). <em>Sensors</em>, 21(21), 7295. <a href="https://www.mdpi.com/1424-8220/21/21/7295">mdpi.com/1424-8220/21/21/7295</a> (Example R09)</li>
<li>Li, D., Zhao, X., Yu, L., Liu, Y., Cheng, W., Chen, Z., Chen, Z., Chen, F., Zhao, C., &amp; Chen, H. (2025). SolverLLM: Leveraging Test-Time Scaling for Optimization Problem via LLM-Guided Search. <a href="https://arxiv.org/abs/2510.16916">arXiv:2510.16916</a> (Example R10)</li>
</ol>

## Classic sources behind other examples
<ul class="refs">
<li>Birge, J. R., &amp; Louveaux, F. (2011). <em>Introduction to Stochastic Programming</em> (2nd ed.). Springer. The farmer problem (R04) and the EVPI and VSS concepts (H04).</li>
<li>Bertsimas, D., &amp; Sim, M. (2004). The price of robustness. <em>Operations Research</em>, 52(1), 35–53. Budget-of-uncertainty robust optimization (H08).</li>
<li>Haverly, C. A. (1978). Studies of the behavior of recursion for the pooling problem. <em>ACM SIGMAP Bulletin</em>, 25, 19–28. The pooling problem (H09).</li>
<li>Miller, C. E., Tucker, A. W., &amp; Zemlin, R. A. (1960). Integer programming formulation of traveling salesman problems. <em>Journal of the ACM</em>, 7(4), 326–329. MTZ constraints (H01, H02).</li>
<li>Rooney, W. C., &amp; Biegler, L. T. (2001). Design for model parameter uncertainty using nonlinear confidence regions. <em>AIChE Journal</em>, 47(8), 1794–1804. The BOD dataset (R05).</li>
<li>Elmachtoub, A. N., &amp; Grigas, P. (2022). Smart "Predict, then Optimize". <em>Management Science</em>, 68(1), 9–26. The SPO+ loss (R03).</li>
</ul>

## Pyomo itself
<ul class="refs">
<li>Bynum, M. L., Hackebeil, G. A., Hart, W. E., Laird, C. D., Nicholson, B. L., Siirola, J. D., Watson, J.-P., &amp; Woodruff, D. L. (2021). <em>Pyomo: Optimization Modeling in Python</em> (3rd ed.). Springer.</li>
<li>Hart, W. E., Watson, J.-P., &amp; Woodruff, D. L. (2011). Pyomo: modeling and solving mathematical programs in Python. <em>Mathematical Programming Computation</em>, 3(3), 219–260.</li>
<li>Pyomo documentation: <a href="https://pyomo.readthedocs.io">pyomo.readthedocs.io</a>. Source code and issue tracker: <a href="https://github.com/Pyomo/pyomo">github.com/Pyomo/pyomo</a>.</li>
</ul>

## Going further
<ul class="refs">
<li>Wolsey, L. A. (2020). <em>Integer Programming</em> (2nd ed.). Wiley. Formulation strength, cuts, branch-and-bound.</li>
<li>Nocedal, J., &amp; Wright, S. J. (2006). <em>Numerical Optimization</em> (2nd ed.). Springer. The theory behind Ipopt-type solvers.</li>
<li>Boyd, S., &amp; Vandenberghe, L. (2004). <em>Convex Optimization</em>. Cambridge University Press. Convexity, duality, modeling (free online).</li>
<li>Biegler, L. T. (2010). <em>Nonlinear Programming: Concepts, Algorithms, and Applications to Chemical Processes</em>. SIAM. Dynamic optimization and collocation.</li>
</ul>
