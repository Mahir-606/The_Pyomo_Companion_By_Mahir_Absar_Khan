@@@ m01
title: Capacitated Facility Location: Fixed Costs and Linking Constraints
concepts: Binary + continuous mix, linking (big-M style) constraints, numpy data, matplotlib plot
summary: Decide which warehouses to open and how to serve customers. The textbook MILP of supply-chain design.
@@@
## Problem
A distributor is considering **five candidate warehouse sites** to serve **ten customers** on a 100 × 100 km map. Opening site *j* costs a fixed amount and gives a capacity. Shipping costs **$1.2 per unit per km**. Which sites should open, and which customers should each site serve, to minimize **fixed + transport** cost? Every customer's demand must be met in full and capacities respected. (Coordinates and demands are randomly generated with a fixed seed so you get the same data.)

## Mathematical model
```model
open[j] ∈ {0,1},  x[i,j] ≥ 0  (units from site j to customer i)

minimize   Σ_j fixed[j]·open[j] + Σ_i Σ_j 1.2·dist[i,j]·x[i,j]
s.t.       Σ_j x[i,j] = demand[i]                 ∀ i     (serve all demand)
           Σ_i x[i,j] ≤ cap[j]·open[j]            ∀ j     (capacity only if open)
           x[i,j] ≤ demand[i]·open[j]             ∀ i,j   (tightening: no flow from closed sites)
```

## Code
```python
import numpy as np                                                    #: NumPy for random data and distances.
import matplotlib.pyplot as plt                                       #: Matplotlib to draw the solution map.
import pyomo.environ as pyo                                           #: Import Pyomo.
                                                                      
rng = np.random.default_rng(7)                                        #: Seeded random generator: same data every run (reproducibility!).
cust_xy = rng.uniform(0, 100, size=(10, 2))                           #: 10 customer coordinates.
site_xy = np.array([[20, 20], [20, 80], [50, 50], [80, 20], [80, 80]])  #: 5 candidate site coordinates.
demand = rng.integers(20, 60, size=10)                                #: Customer demands between 20 and 59 units.
fixed = [900, 1100, 1400, 950, 1000]                                  #: Fixed opening cost per site ($).
cap = [180, 160, 260, 170, 160]                                       #: Capacity per site (units).
dist = np.linalg.norm(cust_xy[:, None, :] - site_xy[None, :, :], axis=2)  #: Broadcasting computes all 10×5 Euclidean distances at once.
                                                                      
m = pyo.ConcreteModel()                                               #: New model.
m.I = pyo.RangeSet(0, 9)                                              #: Customers 0..9 (match NumPy's 0-based rows).
m.J = pyo.RangeSet(0, 4)                                              #: Sites 0..4.
m.open = pyo.Var(m.J, within=pyo.Binary)                              #: Open site j or not.
m.x = pyo.Var(m.I, m.J, within=pyo.NonNegativeReals)                  #: Units shipped from site j to customer i.
                                                                      
m.cost = pyo.Objective(expr=                                          #: Total cost = fixed part + transport part.
    sum(fixed[j] * m.open[j] for j in m.J)                            #: Pay the fixed cost only for opened sites.
    + sum(1.2 * dist[i, j] * m.x[i, j] for i in m.I for j in m.J))    #: Transport cost proportional to distance × units.
                                                                      
m.serve = pyo.Constraint(m.I, rule=lambda m, i: sum(m.x[i, j] for j in m.J) == int(demand[i]))  #: Each customer receives exactly its demand. `int()` converts NumPy ints to Python ints.
m.capacity = pyo.Constraint(m.J, rule=lambda m, j: sum(m.x[i, j] for i in m.I) <= cap[j] * m.open[j])  #: A closed site (open=0) has zero capacity: this **links** binary and continuous variables.
m.link = pyo.Constraint(m.I, m.J, rule=lambda m, i, j: m.x[i, j] <= int(demand[i]) * m.open[j])  #: Redundant for correctness but makes the LP relaxation **tighter**, so the solver finishes faster.
                                                                      
res = pyo.SolverFactory("highs").solve(m)                             #: Solve the MILP.
print("Status:", res.solver.termination_condition, "| total cost:", round(pyo.value(m.cost), 1))  #: Status and objective.
opened = [j for j in m.J if pyo.value(m.open[j]) > 0.5]               #: Which sites opened.
for j in opened:                                                      #: For each open site, list its customers and load.
    served = [i for i in m.I if pyo.value(m.x[i, j]) > 1e-6]          
    load = sum(pyo.value(m.x[i, j]) for i in m.I)                     
    print(f"  Site {j}: serves customers {served}, load {load:.0f}/{cap[j]}")
                                                                      
fig, ax = plt.subplots(figsize=(5.5, 5.5))                            #: Draw the network.
for i in m.I:                                                         
    for j in m.J:                                                     
        if pyo.value(m.x[i, j]) > 1e-6:                               #: Draw a line for every used customer–site link.
            ax.plot(*zip(cust_xy[i], site_xy[j]), color="#9bb7c4", lw=1.5, zorder=1)
ax.scatter(*cust_xy.T, s=demand * 4, color="#06222e", label="customer (size = demand)", zorder=2)
ax.scatter(*site_xy[opened].T, marker="s", s=180, color="#ff2e7e", label="open site", zorder=3)
closed = [j for j in m.J if j not in opened]                          
ax.scatter(*site_xy[closed].T, marker="s", s=180, facecolors="none", edgecolors="#888", label="closed site", zorder=3)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.legend(loc="lower center", fontsize=8, ncol=3)
ax.set_title("Optimal facility network"); fig.tight_layout(); fig.savefig("m01_map.png", dpi=110)  #: Save the figure (the book shows it below).
```

## Understanding the result
The model trades fixed costs against travel. Opening more sites shortens routes but adds fixed costs. The constraint `x[i,j] ≤ demand[i]·open[j]` adds nothing to correctness, yet it is a famous **valid inequality**: it makes the LP relaxation tighter and branch-and-bound much faster on larger instances. Good MILP modeling is often about choosing the *tightest* correct formulation.

## Try it yourself
- Require every customer to be served by **a single** site (single sourcing): add binary `assign[i,j]` with `x[i,j] = demand[i]·assign[i,j]`.
- Delete `m.link`, scale to 60 customers and 15 sites, and compare solve times with `tee=True`.

@@@ m02
title: Markowitz Portfolio and the Efficient Frontier
concepts: quadratic objective, mutable Param in a loop, re-solving, Ipopt, plotting a frontier
summary: Minimize portfolio risk for a target return, then sweep the target to trace the efficient frontier.
@@@
## Problem
An investor splits money across five assets. Expected annual returns and the covariance matrix are estimated from data (illustrative numbers below). For a required expected return *R*, find the weights with the **lowest variance**: no short-selling, weights sum to 1. Then repeat for many values of *R* to draw the **efficient frontier**.

## Mathematical model
```model
minimize     Σ_i Σ_j w[i]·Σ[i,j]·w[j]          (portfolio variance)
subject to   Σ_i μ[i]·w[i] ≥ R                  (target return, R is a mutable Param)
             Σ_i w[i] = 1,   w[i] ≥ 0
```

## Code
```python
import numpy as np                                                       #: NumPy for the data.
import matplotlib.pyplot as plt                                          #: For the frontier plot.
import pyomo.environ as pyo                                              #: Import Pyomo.
                                                                         
assets = ["Bonds", "BlueChip", "Tech", "EmergMkt", "Gold"]               #: Asset names.
mu = np.array([0.04, 0.08, 0.13, 0.11, 0.05])                           #: Expected annual returns.
vol = np.array([0.05, 0.15, 0.28, 0.24, 0.16])                          #: Annual volatilities (std. dev.).
corr = np.array([[1.0, 0.2, 0.1, 0.1, 0.3],                             #: Correlation matrix between assets.
                 [0.2, 1.0, 0.6, 0.5, 0.0],
                 [0.1, 0.6, 1.0, 0.5, -0.1],
                 [0.1, 0.5, 0.5, 1.0, 0.1],
                 [0.3, 0.0, -0.1, 0.1, 1.0]])
cov = np.outer(vol, vol) * corr                                          #: Covariance Σ[i,j] = σ_i σ_j ρ_ij.
n = len(assets)                                                          
                                                                         
m = pyo.ConcreteModel()                                                  #: New model.
m.A = pyo.RangeSet(0, n - 1)                                             #: Asset indices 0..4.
m.w = pyo.Var(m.A, bounds=(0, 1), initialize=1 / n)                      #: Weights in [0, 1], starting from an equal split.
m.R = pyo.Param(initialize=0.08, mutable=True)                           #: Target return as a **mutable** scalar Param, changed inside the loop below.
m.risk = pyo.Objective(expr=sum(m.w[i] * cov[i, j] * m.w[j] for i in m.A for j in m.A))  #: Quadratic variance wᵀΣw.
m.budget = pyo.Constraint(expr=sum(m.w[i] for i in m.A) == 1)            #: Fully invested.
m.target = pyo.Constraint(expr=sum(mu[i] * m.w[i] for i in m.A) >= m.R)  #: Expected return at least R. Uses the mutable Param.
                                                                         
solver = pyo.SolverFactory("ipopt")                                      #: Ipopt solves this convex QP reliably.
solver.solve(m)                                                          #: Solve for R = 8%.
print("Minimum-risk portfolio for an 8% target:")                        
for i in m.A:                                                            
    print(f"  {assets[i]:9s} {pyo.value(m.w[i]):6.1%}")                  #: Weights as percentages.
print(f"  volatility = {pyo.value(m.risk) ** 0.5:.2%}")                  #: √variance = volatility.
                                                                         
frontier = []                                                            #: Collect (risk, return) points.
for R in np.linspace(0.045, 0.13, 18):                                   #: Sweep 18 target returns.
    m.R = float(R)                                                       #: Assigning to a mutable Param updates the constraint instantly.
    res = solver.solve(m)                                                #: Re-solve the same model.
    if res.solver.termination_condition == pyo.TerminationCondition.optimal:  #: Compare against the enum to keep only solved points.
        frontier.append((pyo.value(m.risk) ** 0.5, R))                   
                                                                         
print(f"Frontier points computed: {len(frontier)}")                      
fig, ax = plt.subplots(figsize=(6, 4))                                   #: Plot the efficient frontier.
ax.plot(*zip(*frontier), "-o", color="#ff2e7e", ms=4, label="efficient frontier")
ax.scatter(vol, mu, color="#06222e", zorder=3, label="single assets")   
for i, a in enumerate(assets):                                           
    ax.annotate(a, (vol[i], mu[i]), xytext=(5, -3), textcoords="offset points", fontsize=8)
ax.set_xlabel("volatility (std. dev.)"); ax.set_ylabel("expected return"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("m02_frontier.png", dpi=110)             
```

## Understanding the result
At an 8% target the optimizer spreads money across several assets. **Diversification** lowers volatility below that of most single assets, because correlations are below 1 (gold is even negatively correlated with tech). The loop shows a key Pyomo pattern: **build once, change a mutable Param, re-solve**. This is far faster than rebuilding the model, and it is how sensitivity analyses and Pareto fronts are computed in papers.

## Try it yourself
- Cap any single asset at 40%: change the bounds to `(0, 0.4)`.
- Maximize return minus λ·variance for λ in [1, 5, 20] instead of using a target constraint.

@@@ m03
title: Nurse Rostering: A Healthcare Scheduling MILP
concepts: three-index binary variables, rest-rule constraints, soft constraints with penalties, pandas roster table
summary: Build a fair weekly roster that covers every shift, respects rest rules and honours days-off requests where possible.
@@@
## Problem
A hospital ward has **8 nurses** and runs three shifts per day (Day, Evening, Night) for **7 days**. Required nurses per shift: **Day 2, Evening 2, Night 1**. Rules:

1. A nurse works at most **one shift per day**.
2. A nurse works at most **5 shifts per week** and at least **3**.
3. **No Night shift followed by a Day shift** the next morning (rest rule).
4. Nurses have submitted **days-off requests**. Honour them if possible; each violation costs 10 penalty points.

Minimize penalty points, with a small tie-breaker that discourages nights (1 point each).

## Mathematical model
```model
x[n,d,s] ∈ {0,1}   (nurse n works shift s on day d)

minimize   10·Σ_(n,d)∈Requests Σ_s x[n,d,s]  +  Σ_n Σ_d x[n,d,Night]
s.t.       Σ_n x[n,d,s] = need[s]                      ∀ d,s
           Σ_s x[n,d,s] ≤ 1                             ∀ n,d
           3 ≤ Σ_d Σ_s x[n,d,s] ≤ 5                     ∀ n
           x[n,d,Night] + x[n,d+1,Day] ≤ 1              ∀ n, d < 7
```

## Code
```python
import pandas as pd                                                       #: pandas to print the roster as a table.
import pyomo.environ as pyo                                               #: Import Pyomo.
                                                                          
nurses = ["Ana", "Ben", "Cara", "Dev", "Eli", "Fay", "Gus", "Hana"]       #: Nurse names.
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]                  #: Days of the week.
shifts = ["D", "E", "N"]                                                  #: Day, Evening, Night.
need = {"D": 2, "E": 2, "N": 1}                                           #: Required staff per shift.
requests = {("Ana", "Sat"), ("Ana", "Sun"), ("Ben", "Mon"), ("Cara", "Wed"),  #: Days-off requests as a set of (nurse, day) pairs.
            ("Dev", "Fri"), ("Eli", "Sat"), ("Fay", "Sun"), ("Gus", "Tue"), ("Hana", "Fri")}
                                                                          
m = pyo.ConcreteModel()                                                   #: New model.
m.N = pyo.Set(initialize=nurses)                                          #: Nurses.
m.D = pyo.Set(initialize=days, ordered=True)                              #: Days, ordered so we can use next().
m.S = pyo.Set(initialize=shifts)                                          #: Shifts.
m.x = pyo.Var(m.N, m.D, m.S, within=pyo.Binary)                           #: 8 × 7 × 3 = 168 binary variables.
                                                                          
m.penalty = pyo.Objective(expr=                                           #: Soft constraints live in the objective.
    10 * sum(m.x[n, d, s] for (n, d) in requests for s in m.S)            #: 10 points for every shift worked on a requested day off.
    + sum(m.x[n, d, "N"] for n in m.N for d in m.D))                      #: 1 point per night shift (tie-breaker: spread nights thinly).
                                                                          
@m.Constraint(m.D, m.S)                                                   #: Hard: coverage of every shift on every day.
def coverage(m, d, s):                                                    
    return sum(m.x[n, d, s] for n in m.N) == need[s]                      
                                                                          
@m.Constraint(m.N, m.D)                                                   #: Hard: one shift per nurse per day.
def one_shift(m, n, d):                                                   
    return sum(m.x[n, d, s] for s in m.S) <= 1                            
                                                                          
@m.Constraint(m.N)                                                        #: Hard: weekly workload between 3 and 5 shifts.
def workload(m, n):                                                       
    return pyo.inequality(3, sum(m.x[n, d, s] for d in m.D for s in m.S), 5)  #: `pyo.inequality(lo, expr, hi)` writes a **ranged** constraint lo ≤ expr ≤ hi.
                                                                          
@m.Constraint(m.N, m.D)                                                   #: Hard: rest rule.
def rest(m, n, d):                                                        
    if d == m.D.last():                                                   #: Sunday has no "next day" inside this week...
        return pyo.Constraint.Skip                                        #: ...so **Constraint.Skip** tells Pyomo not to create this index.
    return m.x[n, d, "N"] + m.x[n, m.D.next(d), "D"] <= 1                 #: Night today and Day tomorrow cannot both be 1.
                                                                          
pyo.SolverFactory("highs").solve(m)                                       #: Solve.
                                                                          
roster = pd.DataFrame("", index=nurses, columns=days)                     #: Empty table: nurses × days.
for n in m.N:                                                             
    for d in m.D:                                                         
        for s in m.S:                                                     
            if pyo.value(m.x[n, d, s]) > 0.5:                             
                roster.loc[n, d] = s                                      #: Write the shift letter into the cell.
roster["Total"] = (roster[days] != "").sum(axis=1)                        #: Count shifts per nurse.
print(roster.replace("", "·").to_string())                                #: Show "·" for days off.
broken = [(n, d) for (n, d) in requests if roster.loc[n, d] != ""]        #: Which requests could not be honoured?
print("Penalty:", pyo.value(m.penalty), "| requests broken:", broken or "none")
```

## Understanding the result
All 35 shifts are covered, every rest rule holds, and the requests are honoured (penalty = number of night shifts only). **Hard vs soft constraints** is the key modeling idea: rules that *must* hold are constraints, wishes that *should* hold are penalized in the objective. `Constraint.Skip` and `pyo.inequality` are two syntax tools you will use constantly.

## Try it yourself
- Add a fairness goal: minimize the difference between the most and least loaded nurse (introduce variables `maxload`, `minload`).
- Forbid more than 3 consecutive working days.

@@@ m04
title: Lot Sizing with Setup Costs: The Big-M Switch
concepts: big-M constraints, choosing a tight M, binary setup variables, Expression, summary table
summary: When to switch the machine on: trade setup costs against inventory holding costs.
@@@
## Problem
A machine produces one product over **8 weeks**. Each week it runs, it incurs a **setup cost of $500** regardless of quantity. Holding inventory costs **$2 per unit per week**. Capacity is **300 units/week**. Demand must be met each week, starting with zero stock. When should the machine run, and how much should it make?

| Week | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Demand | 80 | 120 | 60 | 150 | 90 | 40 | 170 | 110 |

## Mathematical model
```model
P[t] ≥ 0, I[t] ≥ 0, y[t] ∈ {0,1}

minimize   Σ_t ( 500·y[t] + 2·I[t] )
s.t.       I[t] = I[t−1] + P[t] − d[t]          (I[0] = 0)
           P[t] ≤ M[t]·y[t],   M[t] = min(capacity, demand from t to the end)
```

## Code
```python
import pyomo.environ as pyo                                       #: Import Pyomo.
                                                                  
demand = [80, 120, 60, 150, 90, 40, 170, 110]                     #: Weekly demand.
SETUP, HOLD, CAP = 500, 2, 300                                    #: Setup cost, holding cost, capacity.
T = len(demand)                                                   
                                                                  
m = pyo.ConcreteModel()                                           #: New model.
m.T = pyo.RangeSet(1, T)                                          #: Weeks 1..8.
m.d = pyo.Param(m.T, initialize={t: demand[t - 1] for t in range(1, T + 1)})  #: Shift Python's 0-based list to 1-based weeks.
m.P = pyo.Var(m.T, within=pyo.NonNegativeReals)                   #: Production.
m.I = pyo.Var(m.T, within=pyo.NonNegativeReals)                   #: End-of-week inventory.
m.y = pyo.Var(m.T, within=pyo.Binary)                             #: 1 if the machine is set up (runs) in week t.
                                                                  
def big_m(t):                                                     #: A *tight* big-M: never produce more than capacity or than all remaining demand.
    return min(CAP, sum(demand[t - 1:]))                          #: Smaller M → tighter LP relaxation → faster solves and fewer numerical issues.
                                                                  
m.cost = pyo.Objective(expr=sum(SETUP * m.y[t] + HOLD * m.I[t] for t in m.T))  #: Setup plus holding cost.
m.balance = pyo.Constraint(m.T, rule=lambda m, t: m.I[t] == (m.I[t - 1] if t > 1 else 0) + m.P[t] - m.d[t])  #: Inventory balance. Integer RangeSets allow `t - 1` directly.
m.setup = pyo.Constraint(m.T, rule=lambda m, t: m.P[t] <= big_m(t) * m.y[t])  #: **Big-M switch**: if y = 0 then P ≤ 0; if y = 1 then P ≤ M (no real limit).
                                                                  
pyo.SolverFactory("highs").solve(m)                               #: Solve.
                                                                  
print(f"Total cost: ${pyo.value(m.cost):,.0f}")                   #: Optimal cost.
print("Week  Setup  Produce  Demand  Inventory")                  #: Plan table.
for t in m.T:                                                     
    print(f"{t:4d} {int(round(pyo.value(m.y[t]))):6d} {int(round(pyo.value(m.P[t]))):8d} {m.d[t]:7d} {int(round(pyo.value(m.I[t]))):10d}")  #: `int(round(...))` hides solver noise such as -0.0000001.
runs = sum(round(pyo.value(m.y[t])) for t in m.T)                 
print(f"Machine runs {runs} of {T} weeks.")                       
```

## Understanding the result
Instead of producing every week (8 × $500 = $4,000 in setups), the optimal plan runs the machine only in **weeks 1, 4 and 7** for a total of **$2,540**. It batches production and carries stock between them. A batch covers future demand only while the extra holding cost stays below one $500 setup. The **big-M** constraint is the workhorse of MILP modeling ("if the binary is 0, the continuous variable must be 0"). Always pick the **smallest valid M**: huge values like 10⁹ weaken the relaxation and cause numerical trouble.

## Try it yourself
- Replace `big_m(t)` with `10**6` and compare the LP relaxation (`pyo.TransformationFactory("core.relax_integer_vars").apply_to(m)`).
- Add a minimum lot size of 100 units when the machine runs: `P[t] ≥ 100·y[t]`.

@@@ m05
title: Minimum-Cost Network Flow: Sets of Arcs
concepts: Set with dimen=2, filtering sets inside rules, node balance, arc capacities
summary: Route goods through a network with capacities using a Set of (from, to) arcs.
@@@
## Problem
A product flows from two plants (P1, P2) through two hubs (H1, H2) to three cities (C1–C3). Each **arc** has a cost per unit and a capacity. Plant supplies: P1 = 60, P2 = 40. City demands: C1 = 30, C2 = 40, C3 = 30. Find the cheapest flow.

| Arc | Cost | Capacity | | Arc | Cost | Capacity |
|---|---|---|---|---|---|---|
| P1→H1 | 2 | 50 | | H1→C2 | 4 | 40 |
| P1→H2 | 4 | 40 | | H2→C2 | 2 | 30 |
| P2→H1 | 3 | 30 | | H2→C3 | 3 | 40 |
| P2→H2 | 1 | 40 | | H1→H2 | 1 | 20 |
| H1→C1 | 3 | 40 | | P1→C1 | 7 | 20 |

## Mathematical model
```model
Arcs A ⊆ N × N,   b[n] = supply (+) or demand (−),   0 ≤ f[i,j] ≤ cap[i,j]

minimize   Σ_(i,j)∈A cost[i,j]·f[i,j]
s.t.       Σ_(n,j)∈A f[n,j] − Σ_(i,n)∈A f[i,n] = b[n]     ∀ n ∈ N   (flow out − flow in)
```

## Code
```python
import pyomo.environ as pyo                                                #: Import Pyomo.
                                                                           
arcs = {("P1", "H1"): (2, 50), ("P1", "H2"): (4, 40), ("P2", "H1"): (3, 30),  #: {(from, to): (cost, capacity)}.
        ("P2", "H2"): (1, 40), ("H1", "C1"): (3, 40), ("H1", "C2"): (4, 40),
        ("H2", "C2"): (2, 30), ("H2", "C3"): (3, 40), ("H1", "H2"): (1, 20),
        ("P1", "C1"): (7, 20)}
b = {"P1": 60, "P2": 40, "H1": 0, "H2": 0, "C1": -30, "C2": -40, "C3": -30}  #: Net supply: positive = source, negative = sink, 0 = transit.
                                                                           
m = pyo.ConcreteModel()                                                    #: New model.
m.N = pyo.Set(initialize=b.keys())                                         #: Nodes.
m.A = pyo.Set(within=m.N * m.N, initialize=arcs.keys())                    #: A **2-dimensional set** of arcs. `within=m.N * m.N` validates that endpoints are real nodes.
m.cost = pyo.Param(m.A, initialize={a: v[0] for a, v in arcs.items()})     #: Cost per arc.
m.cap = pyo.Param(m.A, initialize={a: v[1] for a, v in arcs.items()})      #: Capacity per arc.
m.f = pyo.Var(m.A, bounds=lambda m, i, j: (0, m.cap[i, j]))                #: Flow on each arc, bounded by capacity. A 2-D set gives the rule **two** index arguments.
                                                                           
m.total = pyo.Objective(expr=sum(m.cost[a] * m.f[a] for a in m.A))         #: Iterating over `m.A` yields tuples; `m.f[a]` accepts the tuple directly.
                                                                           
@m.Constraint(m.N)                                                         #: Flow conservation at every node.
def balance(m, n):                                                         
    out_flow = sum(m.f[i, j] for (i, j) in m.A if i == n)                  #: Arcs leaving n (filter by tail node).
    in_flow = sum(m.f[i, j] for (i, j) in m.A if j == n)                   #: Arcs entering n (filter by head node).
    return out_flow - in_flow == b[n]                                      #: Out − in = net supply.
                                                                           
pyo.SolverFactory("highs").solve(m)                                        #: Solve.
print("Minimum cost:", pyo.value(m.total))                                 
for (i, j) in m.A:                                                         #: Show used arcs and whether they are saturated.
    f = pyo.value(m.f[i, j])                                               
    if f > 1e-6:                                                           
        full = "  (at capacity)" if abs(f - m.cap[i, j]) < 1e-6 else ""    
        print(f"  {i} -> {j}: {f:4.0f}{full}")                             
```

## Understanding the result
Flow avoids the expensive direct arc P1→C1 and routes through the hubs. Several arcs run **at capacity**: those are the bottlenecks, and their duals would tell you what extra capacity is worth (see Example E10). Defining arcs as a **2-D Set** rather than a full N×N matrix is essential for sparse networks: a road network with 10,000 nodes has about 30,000 arcs, not 100,000,000.

For big networks, precompute in/out arc lists once (a dict of lists) instead of filtering `m.A` inside every constraint. Filtering costs O(|A|) per node.

## Try it yourself
- Precompute `out_arcs = {n: [...]}` and `in_arcs` and rewrite `balance` with them.
- Turn it into a shortest-path model: supply 1 at P1, demand 1 at C3, no capacities.

@@@ m06
title: Regression as Optimization: Least Squares vs Least Absolute Deviations
concepts: nonlinear (quadratic) objective, auxiliary variables for absolute values, comparing solvers, data analysis
summary: Fit a line to noisy data with outliers two ways and see why the L1 fit is robust.
@@@
## Problem
You measured 30 (x, y) data points from a process that is roughly y = 2 + 0.5x, but **four measurements are corrupted** (large outliers). Fit the line *y = a + b·x* in two ways:

1. **Least squares (L2):** minimize Σ (yᵢ − a − b·xᵢ)². Classic regression.
2. **Least absolute deviations (L1):** minimize Σ |yᵢ − a − b·xᵢ|. More robust to outliers, and an **LP**.

Compare the fitted coefficients with the true ones.

## Mathematical model
```model
L2:   minimize  Σ_i (y_i − a − b·x_i)²                                  (QP, Ipopt)

L1:   minimize  Σ_i e_i
      s.t.      e_i ≥  y_i − a − b·x_i,   e_i ≥ −(y_i − a − b·x_i)        (LP, HiGHS)
```

## Code
```python
import numpy as np                                                       #: Data generation.
import matplotlib.pyplot as plt                                          #: Plot.
import pyomo.environ as pyo                                              #: Import Pyomo.
                                                                         
rng = np.random.default_rng(3)                                           #: Seeded RNG.
x = np.linspace(0, 20, 30)                                               #: 30 x-values.
y = 2 + 0.5 * x + rng.normal(0, 0.6, 30)                                 #: True line plus Gaussian noise.
y[[5, 12, 20, 27]] += np.array([9, -8, 10, 12])                          #: Corrupt four points with large outliers.
                                                                         
def build(kind):                                                         #: A small **model factory**: returns a model for "L2" or "L1".
    m = pyo.ConcreteModel()                                              
    m.I = pyo.RangeSet(0, len(x) - 1)                                    #: Data point indices.
    m.a = pyo.Var(initialize=0.0)                                        #: Intercept: free variable (no bounds).
    m.b = pyo.Var(initialize=0.0)                                        #: Slope: free variable.
    m.resid = pyo.Expression(m.I, rule=lambda m, i: float(y[i]) - m.a - m.b * float(x[i]))  #: Named residual expression rᵢ = yᵢ − a − b·xᵢ.
    if kind == "L2":                                                     
        m.obj = pyo.Objective(expr=sum(m.resid[i] ** 2 for i in m.I))    #: Sum of squared residuals.
    else:                                                                
        m.e = pyo.Var(m.I, within=pyo.NonNegativeReals)                  #: Auxiliary eᵢ ≥ |rᵢ| (the standard absolute-value trick).
        m.pos = pyo.Constraint(m.I, rule=lambda m, i: m.e[i] >= m.resid[i])   #: eᵢ ≥ rᵢ
        m.neg = pyo.Constraint(m.I, rule=lambda m, i: m.e[i] >= -m.resid[i])  #: eᵢ ≥ −rᵢ. Minimizing Σeᵢ pushes eᵢ down to exactly |rᵢ|.
        m.obj = pyo.Objective(expr=sum(m.e[i] for i in m.I))             
    return m                                                             
                                                                         
l2 = build("L2"); pyo.SolverFactory("ipopt").solve(l2)                   #: Quadratic objective → nonlinear solver.
l1 = build("L1"); pyo.SolverFactory("highs").solve(l1)                   #: Linear program → LP solver.
                                                                         
print("            intercept a   slope b")                               
print(f"truth            2.000     0.500")                               
for name, mod in [("least squares", l2), ("least abs dev", l1)]:         
    print(f"{name:14s} {pyo.value(mod.a):8.3f}  {pyo.value(mod.b):8.3f}")
ols = np.polyfit(x, y, 1)                                                #: Cross-check L2 with NumPy's closed-form regression.
print(f"numpy polyfit  {ols[1]:8.3f}  {ols[0]:8.3f}   (should match least squares)")
                                                                         
fig, ax = plt.subplots(figsize=(6, 3.8))                                 #: Visual comparison.
ax.scatter(x, y, color="#06222e", s=18, label="data (4 outliers)")       
xx = np.array([0, 20])                                                   
ax.plot(xx, pyo.value(l2.a) + pyo.value(l2.b) * xx, color="#888", lw=2, label="least squares")
ax.plot(xx, pyo.value(l1.a) + pyo.value(l1.b) * xx, color="#ff2e7e", lw=2, label="least absolute deviations")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("m06_fit.png", dpi=110)
```

## Understanding the result
The outliers pull the least-squares slope up to **0.62**, while the L1 fit gives **0.54**, much closer to the true 0.5. Least squares squares each residual, so one huge outlier carries enormous weight. Absolute deviations weigh every point in proportion to its distance. Two transferable lessons:

1. **Absolute values become linear** with one auxiliary variable and two constraints. The same trick handles "minimize the maximum deviation" (Chebyshev fit), robust losses and fairness objectives.
2. **Optimization is a data-analysis tool.** Many estimators (quantile regression, LASSO, SVMs, sparse regression with cardinality constraints) are optimization problems you can write in Pyomo and extend with extra constraints. For example, you can force a coefficient to be non-negative, something closed-form methods cannot do.

## Try it yourself
- Implement **quantile regression** at τ = 0.9: minimize Σ (τ·uᵢ + (1−τ)·vᵢ) with rᵢ = uᵢ − vᵢ, uᵢ, vᵢ ≥ 0.
- Add the constraint `b ≤ 0.45` to both models and see how each reacts.

@@@ m07
title: Bin Packing: Minimizing Containers with Symmetry Breaking
concepts: assignment + capacity linking, symmetry-breaking constraints, solver options (time limit), tee
summary: Pack items into the fewest identical bins. Shows why symmetry breaking matters.
@@@
## Problem
Fourteen boxes with the weights below must be loaded into identical trucks with a capacity of **100 kg** each. Use as few trucks as possible.

Weights (kg): 42, 63, 25, 18, 77, 51, 34, 29, 46, 12, 58, 38, 21, 66

## Mathematical model
```model
y[b] ∈ {0,1} (truck b used),   x[i,b] ∈ {0,1} (item i in truck b)

minimize   Σ_b y[b]
s.t.       Σ_b x[i,b] = 1                         ∀ i    (each item packed once)
           Σ_i w[i]·x[i,b] ≤ 100·y[b]             ∀ b    (capacity, only if used)
           y[b] ≥ y[b+1]                          ∀ b    (symmetry breaking: use trucks in order)
```

## Code
```python
import math                                                                   #: For the lower bound.
import pyomo.environ as pyo                                                   #: Import Pyomo.
                                                                              
w = [42, 63, 25, 18, 77, 51, 34, 29, 46, 12, 58, 38, 21, 66]                  #: Item weights.
CAP = 100                                                                     #: Truck capacity.
n = len(w)                                                                    
lower_bound = math.ceil(sum(w) / CAP)                                         #: No packing can use fewer than ⌈total weight / capacity⌉ trucks.
                                                                              
m = pyo.ConcreteModel()                                                       #: New model.
m.I = pyo.RangeSet(0, n - 1)                                                  #: Items.
m.B = pyo.RangeSet(0, n - 1)                                                  #: Potential trucks (worst case: one item per truck).
m.y = pyo.Var(m.B, within=pyo.Binary)                                         #: Truck used?
m.x = pyo.Var(m.I, m.B, within=pyo.Binary)                                    #: Item i placed in truck b?
                                                                              
m.trucks = pyo.Objective(expr=sum(m.y[b] for b in m.B))                       #: Minimize trucks used.
m.assign = pyo.Constraint(m.I, rule=lambda m, i: sum(m.x[i, b] for b in m.B) == 1)  #: Every item goes into exactly one truck.
m.capacity = pyo.Constraint(m.B, rule=lambda m, b: sum(w[i] * m.x[i, b] for i in m.I) <= CAP * m.y[b])  #: Capacity, active only in used trucks.
m.order = pyo.Constraint(m.B, rule=lambda m, b: m.y[b] >= m.y[b + 1] if b < n - 1 else pyo.Constraint.Skip)  #: Symmetry breaking: truck b+1 may be used only if truck b is.
                                                                              
solver = pyo.SolverFactory("highs")                                           #: HiGHS.
solver.options["time_limit"] = 60                                             #: **Solver options** are passed through a dict. Option names depend on the solver.
res = solver.solve(m, tee=False)                                              #: `tee=True` would stream the solver log to the screen. Useful for long runs.
                                                                              
used = int(round(pyo.value(m.trucks)))                                        
print(f"Status: {res.solver.termination_condition}; trucks used: {used} (lower bound {lower_bound})")
for b in m.B:                                                                 #: List contents of each used truck.
    items = [w[i] for i in m.I if pyo.value(m.x[i, b]) > 0.5]                 
    if items:                                                                 
        print(f"  truck {b}: {items}  → {sum(items)} kg")                     
```

## Understanding the result
The solver reaches the theoretical lower bound, which proves the packing is optimal. Without `m.order`, any permutation of trucks is an equally good solution, so with 14 potential trucks there are billions of identical-looking solutions. Branch-and-bound would waste time exploring them. **Symmetry breaking** is one of the most effective speed-ups in scheduling and packing models.

## Try it yourself
- Remove `m.order`, set `tee=True`, and compare the number of branch-and-bound nodes.
- Add a rule that items 4 (77 kg) and 13 (66 kg) contain chemicals that cannot share a truck.

@@@ m08
title: Single-Machine Scheduling with Disjunctive Big-M Constraints
concepts: start-time variables, ordering binaries, either-or constraints, weighted completion time
summary: Sequence jobs on one machine with release dates to minimize weighted completion time.
@@@
## Problem
Six jobs must be processed on **one machine**, one at a time, without interruption. Each job has a processing time *p*, a release time *r* (it cannot start earlier) and an importance weight *w*. Minimize the **weighted sum of completion times** Σ wⱼCⱼ.

| Job | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| p (h) | 4 | 2 | 6 | 3 | 5 | 1 |
| r (h) | 0 | 1 | 2 | 0 | 6 | 8 |
| w | 2 | 5 | 1 | 3 | 4 | 6 |

## Mathematical model
```model
S[j] ≥ r[j] (start time),   y[i,j] ∈ {0,1} (1 if i is before j), for i < j

minimize   Σ_j w[j]·(S[j] + p[j])
s.t.       S[i] + p[i] ≤ S[j] + M·(1 − y[i,j])       (if i before j)
           S[j] + p[j] ≤ S[i] + M·y[i,j]             (if j before i)
```

## Code
```python
import itertools                                                         #: To enumerate job pairs.
import pyomo.environ as pyo                                              #: Import Pyomo.
                                                                         
p = {"A": 4, "B": 2, "C": 6, "D": 3, "E": 5, "F": 1}                     #: Processing times.
r = {"A": 0, "B": 1, "C": 2, "D": 0, "E": 6, "F": 8}                     #: Release times.
w = {"A": 2, "B": 5, "C": 1, "D": 3, "E": 4, "F": 6}                     #: Weights.
M = max(r.values()) + sum(p.values())                                    #: A safe big-M: no job can finish after (latest release + total work).
                                                                         
m = pyo.ConcreteModel()                                                  #: New model.
m.J = pyo.Set(initialize=p.keys())                                       #: Jobs.
m.PAIRS = pyo.Set(initialize=list(itertools.combinations(p.keys(), 2)), dimen=2)  #: All unordered pairs (i, j) with i before j alphabetically: 15 pairs.
m.S = pyo.Var(m.J, bounds=lambda m, j: (r[j], M))                        #: Start time ≥ release time.
m.y = pyo.Var(m.PAIRS, within=pyo.Binary)                                #: Order decision for each pair.
                                                                         
m.C = pyo.Expression(m.J, rule=lambda m, j: m.S[j] + p[j])               #: Completion time as a named Expression.
m.obj = pyo.Objective(expr=sum(w[j] * m.C[j] for j in m.J))              #: Weighted completion time.
                                                                         
@m.Constraint(m.PAIRS)                                                   #: First half of the disjunction for every pair.
def i_before_j(m, i, j):                                                 
    return m.C[i] <= m.S[j] + M * (1 - m.y[i, j])                        #: If y=1, i must finish before j starts; if y=0 the M makes it inactive.
                                                                         
@m.Constraint(m.PAIRS)                                                   #: Second half.
def j_before_i(m, i, j):                                                 
    return m.C[j] <= m.S[i] + M * m.y[i, j]                              #: If y=0, j must finish before i starts.
                                                                         
pyo.SolverFactory("highs").solve(m)                                      #: Solve.
                                                                         
order = sorted(m.J, key=lambda j: pyo.value(m.S[j]))                     #: Sort jobs by start time to read the sequence.
print("Sequence:", " → ".join(order))                                    
print("Job  start  end  weight")                                         
for j in order:                                                          
    print(f"  {j}  {pyo.value(m.S[j]):5.0f} {pyo.value(m.C[j]):4.0f} {w[j]:6d}")
print("Weighted completion time:", round(pyo.value(m.obj), 2))  #: Round away floating-point noise (e.g. 192.999999).                     
```

## Understanding the result
High-weight, short jobs (B, F, D) get priority, delayed only by their release times. The model writes "either i before j **or** j before i" with one binary and a big-M, the classic **disjunctive** formulation. It works, but its LP relaxation is weak (with fractional y both constraints almost vanish). For larger instances, the GDP approach in Example H5 or a dedicated constraint-programming solver often performs better.

## Try it yourself
- Add due dates and minimize total tardiness Σ max(0, Cⱼ − dⱼ) (use Tⱼ ≥ Cⱼ − dⱼ, Tⱼ ≥ 0).
- Add a second identical machine (assignment binaries + pairwise constraints only for jobs on the same machine).

@@@ m09
title: Piecewise-Linear Costs: Quantity Discounts with Piecewise
concepts: Piecewise component, breakpoints, pw_constr_type, pw_repn (INC), nonconvex cost
summary: Buy from two suppliers whose unit price drops with volume, modeled with Pyomo's Piecewise.
@@@
## Problem
A plant needs **1,500 tons** of raw material. Two suppliers offer volume discounts, so their **total cost** is piecewise-linear (and concave: each extra ton gets cheaper):

| Supplier A: tons | 0 | 500 | 1,000 | 1,500 |
|---|---|---|---|---|
| total cost ($) | 0 | 50,000 | 90,000 | 120,000 |

| Supplier B: tons | 0 | 400 | 800 | 1,200 |
|---|---|---|---|---|
| total cost ($) | 0 | 44,000 | 80,000 | 108,000 |

How much should be bought from each supplier?

## Mathematical model
```model
q[s] = tons bought from s,   cost[s] = f_s(q[s])  (piecewise-linear)

minimize   cost[A] + cost[B]
s.t.       q[A] + q[B] = 1500
           cost[s] = f_s(q[s])      modeled with binaries because f_s is concave
```

## Code
```python
import pyomo.environ as pyo                                                  #: Import Pyomo.
                                                                             
breaks = {"A": [0, 500, 1000, 1500], "B": [0, 400, 800, 1200]}               #: Breakpoints (tons) for each supplier.
costs = {"A": [0, 50000, 90000, 120000], "B": [0, 44000, 80000, 108000]}     #: Total cost at each breakpoint.
NEED = 1500                                                                  #: Tons required.
                                                                             
m = pyo.ConcreteModel()                                                      #: New model.
m.S = pyo.Set(initialize=["A", "B"])                                         #: Suppliers.
m.q = pyo.Var(m.S, bounds=lambda m, s: (0, breaks[s][-1]))                   #: Tons bought; the domain must lie inside the breakpoints.
m.cost = pyo.Var(m.S, within=pyo.NonNegativeReals)                           #: Cost from each supplier (defined by the Piecewise below).
                                                                             
def cost_curve(m, s, q):                                                     #: f_rule: given index s and a breakpoint value q, return the cost there.
    return costs[s][breaks[s].index(q)]                                      #: Look up the matching cost for that breakpoint.
                                                                             
m.pw = pyo.Piecewise(                                                        #: **Piecewise** links y = f(x) for an indexed pair of variables.
    m.S,                                                                     #: Index set: one curve per supplier.
    m.cost, m.q,                                                             #: Order is (y-variable, x-variable): cost = f(q).
    pw_pts=breaks,                                                           #: Breakpoints for each index (dict of lists).
    f_rule=cost_curve,                                                       #: Function giving f at each breakpoint.
    pw_constr_type="EQ",                                                     #: "EQ": cost == f(q). ("LB"/"UB" give ≥ / ≤, valid only for convex/concave cases.)
    pw_repn="INC",                                                           #: Representation. "INC" (incremental) adds binaries, needed for this concave cost.
)                                                                            
                                                                             
m.total = pyo.Objective(expr=sum(m.cost[s] for s in m.S))                    #: Minimize total purchase cost.
m.need = pyo.Constraint(expr=sum(m.q[s] for s in m.S) == NEED)               #: Buy exactly what is needed.
                                                                             
pyo.SolverFactory("highs").solve(m)                                          #: The INC representation is a MILP, so HiGHS works.
for s in m.S:                                                                
    q, c = pyo.value(m.q[s]), pyo.value(m.cost[s])                           
    print(f"Supplier {s}: {q:6.0f} t   cost ${c:9,.0f}   avg ${c / q if q else 0:6.1f}/t")
print(f"Total cost: ${pyo.value(m.total):,.0f}")                             
split = 750                                                                  #: Compare with a naive 50/50 split...
naive = (50000 + 250 * 80) + (80000 - 50 * 90)                               #: ...cost A(750) = 50k + 250·80 = 70k; B(750) = 80k − 50·90 = 75.5k (interpolated).
print(f"Naive 50/50 split would cost ${naive:,.0f}")                         
```

## Understanding the result
The optimum buys **all 1,500 t from supplier A for $120,000**, versus $145,500 for a naive 50/50 split. Because the costs are **concave** (volume discounts), it pays to *concentrate* purchases rather than split them. A pure LP cannot capture this, since it would happily "average" segments. `pyo.Piecewise` builds the binary logic for you. Rules of thumb:

| Cost shape | Minimizing | Representation |
|---|---|---|
| Convex (increasing marginal cost) | fine as an LP | `pw_repn="CC"` or LB with `pw_constr_type` |
| Concave / irregular | needs binaries | `"INC"`, `"DCC"`, `"SOS2"` (if the solver supports SOS) |

## Try it yourself
- Add a third supplier with a flat price of $95/t up to 600 t.
- Try `pw_repn="DCC"` and `"DLOG"` and compare variable counts with `m.statistics` (or `len(list(m.component_data_objects(pyo.Var)))`).

@@@ m10
title: Two-Echelon Supply Chain from pandas DataFrames
concepts: pandas → dict conversion, sparse Sets, flow conservation at DCs, results back to DataFrame
summary: A plants → distribution centres → customers network built entirely from tabular data.
@@@
## Problem
A company has **2 plants**, **3 candidate distribution centres (DCs)** and **5 customer regions**. Plants have production capacity and unit production cost; DCs have a fixed opening cost and throughput capacity; every lane has a unit transport cost. Choose which DCs to open and the flows to minimize total cost while meeting demand. All data comes in **pandas DataFrames**, as it would from CSV/Excel files in a real project.

## Mathematical model
```model
minimize   Σ_p prod[p]·Σ_d f[p,d] + Σ_(p,d) c1[p,d]·f[p,d] + Σ_(d,k) c2[d,k]·g[d,k] + Σ_d fixed[d]·open[d]
s.t.       Σ_d f[p,d] ≤ cap[p]                  ∀ plants p
           Σ_p f[p,d] = Σ_k g[d,k]              ∀ DCs d       (flow in = flow out)
           Σ_k g[d,k] ≤ thru[d]·open[d]         ∀ DCs d
           Σ_d g[d,k] = demand[k]               ∀ customers k
```

## Code
```python
import pandas as pd                                                             #: pandas for tabular data.
import pyomo.environ as pyo                                                     #: Import Pyomo.
                                                                                
plants = pd.DataFrame({"plant": ["P1", "P2"], "cap": [900, 700], "prod_cost": [5.0, 4.5]})  #: Plant table (would normally be pd.read_csv(...)).
dcs = pd.DataFrame({"dc": ["D1", "D2", "D3"], "fixed": [3000, 2500, 2800], "thru": [800, 600, 700]})  #: DC table.
cust = pd.DataFrame({"cust": ["K1", "K2", "K3", "K4", "K5"], "demand": [200, 300, 250, 180, 270]})  #: Customer table.
lane1 = pd.DataFrame([("P1", "D1", 2.0), ("P1", "D2", 3.5), ("P1", "D3", 4.0),  #: Plant→DC lanes as rows (from, to, cost).
                      ("P2", "D1", 3.0), ("P2", "D2", 1.5), ("P2", "D3", 2.5)], columns=["plant", "dc", "cost"])
lane2 = pd.DataFrame([("D1", "K1", 1.0), ("D1", "K2", 2.0), ("D1", "K3", 3.5),  #: DC→customer lanes. Sparse: not every pair exists.
                      ("D2", "K2", 1.5), ("D2", "K3", 1.0), ("D2", "K4", 2.5),
                      ("D3", "K3", 2.0), ("D3", "K4", 1.0), ("D3", "K5", 1.2), ("D1", "K5", 4.0)], columns=["dc", "cust", "cost"])
                                                                                
m = pyo.ConcreteModel()                                                         #: New model.
m.P = pyo.Set(initialize=plants["plant"])                                       #: A pandas Series can initialize a Set directly.
m.D = pyo.Set(initialize=dcs["dc"])                                             
m.K = pyo.Set(initialize=cust["cust"])                                          
m.L1 = pyo.Set(initialize=list(lane1[["plant", "dc"]].itertuples(index=False, name=None)), dimen=2)  #: Lanes as a 2-D set of (plant, dc) tuples.
m.L2 = pyo.Set(initialize=list(lane2[["dc", "cust"]].itertuples(index=False, name=None)), dimen=2)  #: (dc, customer) lanes.
                                                                                
m.cap = pyo.Param(m.P, initialize=plants.set_index("plant")["cap"].to_dict())   #: **The key pandas idiom**: `set_index(key)[column].to_dict()` → {key: value}.
m.pcost = pyo.Param(m.P, initialize=plants.set_index("plant")["prod_cost"].to_dict())
m.fixed = pyo.Param(m.D, initialize=dcs.set_index("dc")["fixed"].to_dict())     
m.thru = pyo.Param(m.D, initialize=dcs.set_index("dc")["thru"].to_dict())       
m.dem = pyo.Param(m.K, initialize=cust.set_index("cust")["demand"].to_dict())   
m.c1 = pyo.Param(m.L1, initialize=lane1.set_index(["plant", "dc"])["cost"].to_dict())  #: A MultiIndex gives tuple keys {(plant, dc): cost}. Exactly what a 2-D Param wants.
m.c2 = pyo.Param(m.L2, initialize=lane2.set_index(["dc", "cust"])["cost"].to_dict())
                                                                                
m.f = pyo.Var(m.L1, within=pyo.NonNegativeReals)                                #: Plant→DC flow, only on existing lanes.
m.g = pyo.Var(m.L2, within=pyo.NonNegativeReals)                                #: DC→customer flow.
m.open = pyo.Var(m.D, within=pyo.Binary)                                        #: Open DC?
                                                                                
m.cost = pyo.Objective(expr=                                                    #: Total cost.
    sum((m.pcost[p] + m.c1[p, d]) * m.f[p, d] for (p, d) in m.L1)               #: Production + inbound transport.
    + sum(m.c2[d, k] * m.g[d, k] for (d, k) in m.L2)                            #: Outbound transport.
    + sum(m.fixed[d] * m.open[d] for d in m.D))                                 #: DC fixed costs.
m.plant_cap = pyo.Constraint(m.P, rule=lambda m, p: sum(m.f[p, d] for (pp, d) in m.L1 if pp == p) <= m.cap[p])  #: Plant capacity.
m.conserve = pyo.Constraint(m.D, rule=lambda m, d:                              #: Flow conservation at each DC.
    sum(m.f[p, dd] for (p, dd) in m.L1 if dd == d) == sum(m.g[dd, k] for (dd, k) in m.L2 if dd == d))
m.dc_cap = pyo.Constraint(m.D, rule=lambda m, d: sum(m.g[dd, k] for (dd, k) in m.L2 if dd == d) <= m.thru[d] * m.open[d])  #: Throughput only if open.
m.demand = pyo.Constraint(m.K, rule=lambda m, k: sum(m.g[d, kk] for (d, kk) in m.L2 if kk == k) == m.dem[k])  #: Meet demand.
                                                                                
pyo.SolverFactory("highs").solve(m)                                             #: Solve.
                                                                                
print(f"Total cost: ${pyo.value(m.cost):,.0f}")                                 
print("Open DCs:", [d for d in m.D if pyo.value(m.open[d]) > 0.5])              
flows = pd.DataFrame([(d, k, pyo.value(m.g[d, k])) for (d, k) in m.L2], columns=["dc", "cust", "units"])  #: Results back into a DataFrame...
table = flows.pivot(index="dc", columns="cust", values="units").fillna(0)       #: ...and pivot into a DC × customer matrix.
print(table.round(0).astype(int).to_string())                                   #: Missing lanes show as 0. Export with `table.to_csv("flows.csv")`.
```

## Understanding the result
Most real research code looks like this: data lives in CSV/Excel → pandas → dictionaries → Pyomo Params. The results go back to pandas for tables and plots. Memorize the two idioms: `df.set_index(key)[col].to_dict()` for Params, and `list(df[[a, b]].itertuples(index=False, name=None))` for 2-D Sets. With these, scaling from 5 customers to 5,000 means changing only the CSV files.

## Try it yourself
- Save the input tables to CSV, then rebuild the model by reading them back with `pd.read_csv`.
- Add a CO₂ cost of $0.3 per unit on all plant→DC lanes from P1.
