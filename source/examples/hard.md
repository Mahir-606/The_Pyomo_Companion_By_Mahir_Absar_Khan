@@@ h01
title: The Traveling Salesperson Problem with MTZ Subtour Elimination
concepts: sparse arc Set, MTZ constraints, extracting a tour from binaries, brute-force verification
summary: Find the shortest round trip through 10 cities and prove it by enumeration.
@@@
## Problem
A field technician must visit **10 sites** (site 0 is the office) exactly once and return to the office, travelling the **shortest total distance**. Site coordinates are random (seeded). Formulate the TSP with the **Miller–Tucker–Zemlin (MTZ)** constraints, then verify the answer by checking all 9! = 362,880 tours.

## Mathematical model
```model
x[i,j] ∈ {0,1} for i ≠ j (travel i → j),   u[i] ∈ [1, n−1] for i ≥ 1 (visit order)

minimize   Σ dist[i,j]·x[i,j]
s.t.       Σ_j x[i,j] = 1   ∀ i         (leave every city once)
           Σ_i x[i,j] = 1   ∀ j         (enter every city once)
           u[i] − u[j] + (n−1)·x[i,j] ≤ n − 2     ∀ i ≠ j, i,j ≥ 1      (MTZ: no subtours)
```

## Code
```python
import itertools, math                                                        #: For brute-force verification.
import numpy as np                                                            #: Coordinates and distances.
import matplotlib.pyplot as plt                                               #: Tour plot.
import pyomo.environ as pyo                                                   #: Import Pyomo.
                                                                              
n = 10                                                                        #: Number of cities (0 = office).
xy = np.random.default_rng(11).uniform(0, 100, (n, 2))                        #: Random coordinates.
dist = {(i, j): float(np.hypot(*(xy[i] - xy[j]))) for i in range(n) for j in range(n) if i != j}  #: Euclidean distance for every ordered pair.
                                                                              
m = pyo.ConcreteModel()                                                       #: New model.
m.N = pyo.RangeSet(0, n - 1)                                                  #: Cities.
m.A = pyo.Set(initialize=dist.keys(), dimen=2)                                #: Arcs: all ordered pairs with i ≠ j (no self-loops).
m.x = pyo.Var(m.A, within=pyo.Binary)                                         #: Travel decision per arc.
m.u = pyo.Var(m.N, bounds=(1, n - 1))                                         #: MTZ order variables (u[0] is unused but harmless).
                                                                              
m.length = pyo.Objective(expr=sum(dist[a] * m.x[a] for a in m.A))             #: Total travelled distance.
m.leave = pyo.Constraint(m.N, rule=lambda m, i: sum(m.x[i, j] for j in m.N if j != i) == 1)  #: Out-degree 1.
m.enter = pyo.Constraint(m.N, rule=lambda m, j: sum(m.x[i, j] for i in m.N if i != j) == 1)  #: In-degree 1.
                                                                              
@m.Constraint(m.A)                                                            #: MTZ for every arc not touching the office.
def mtz(m, i, j):                                                             
    if i == 0 or j == 0:                                                      
        return pyo.Constraint.Skip                                            #: The office is the tour's start, so it is excluded.
    return m.u[i] - m.u[j] + (n - 1) * m.x[i, j] <= n - 2                     #: If i→j is used then u[j] ≥ u[i] + 1: positions strictly increase, so no cycle can avoid city 0.
                                                                              
res = pyo.SolverFactory("highs").solve(m)                                     #: Solve.
                                                                              
succ = {i: j for (i, j) in m.A if pyo.value(m.x[i, j]) > 0.5}                 #: Successor of each city from the binary solution.
tour, city = [0], succ[0]                                                     #: Walk the successor map from the office...
while city != 0:                                                              
    tour.append(city); city = succ[city]                                      #: ...until we return.
print("Tour:", " → ".join(map(str, tour + [0])))                              
print(f"MILP length: {pyo.value(m.length):.2f}")                              
                                                                              
best = min(itertools.permutations(range(1, n)),                               #: Brute force: try every order of cities 1..9 (362,880 tours).
           key=lambda p: sum(dist[a, b] for a, b in zip((0,) + p, p + (0,))))
best_len = sum(dist[a, b] for a, b in zip((0,) + best, best + (0,)))           
print(f"Brute force: {best_len:.2f}  (match: {math.isclose(best_len, pyo.value(m.length), rel_tol=1e-6)})")
                                                                              
fig, ax = plt.subplots(figsize=(5, 5))                                        #: Draw the tour.
pts = xy[tour + [0]]                                                          
ax.plot(pts[:, 0], pts[:, 1], "-", color="#ff2e7e", lw=2)                     
ax.scatter(*xy.T, color="#06222e", zorder=3)                                  
for i in range(n):                                                            
    ax.annotate(str(i), xy[i], xytext=(4, 4), textcoords="offset points", fontsize=9)
ax.set_title("Optimal tour (MTZ formulation)"); fig.tight_layout(); fig.savefig("h01_tour.png", dpi=110)
```

## Understanding the result
The MILP and brute force agree, so the tour is optimal. Without the MTZ constraints the degree constraints alone would allow **subtours** (e.g., 1→4→1 plus a separate loop through the rest). MTZ adds only O(n²) constraints, but its LP relaxation is weak. Serious TSP research uses **lazy subtour-elimination cuts** added in a loop (solve → find subtours → add cuts → re-solve), which you can implement with a `ConstraintList` exactly like the Benders loop in Example H10.

## Try it yourself
- Implement the cut loop: drop MTZ, solve, detect cycles in `succ`, add Σ_(i,j∈S) x[i,j] ≤ |S| − 1, repeat.
- Make the problem asymmetric (one-way streets) by multiplying some distances by 1.5.

@@@ h02
title: Capacitated Vehicle Routing (CVRP) with Load-Based MTZ Constraints
concepts: depot handling, load variables, fleet-size constraint, route extraction
summary: Plan delivery routes for a fleet of capacity-limited vans from one depot.
@@@
## Problem
A pharmacy distributor delivers to **10 clinics** from a central **depot**. Each van carries at most **20 boxes**, and at most **4 vans** are available. Clinic demands are between 2 and 9 boxes. Find routes (each starting and ending at the depot) that serve every clinic exactly once with the **minimum total distance**.

## Mathematical model
```model
x[i,j] ∈ {0,1},   q[i] = load on the van after visiting i,   d[i] ≤ q[i] ≤ Q

minimize   Σ dist[i,j]·x[i,j]
s.t.       Σ_j x[i,j] = 1,  Σ_j x[j,i] = 1          ∀ clinics i
           Σ_j x[0,j] = Σ_j x[j,0] ≤ K              (vans leaving = returning ≤ fleet)
           q[j] ≥ q[i] + d[j] − Q·(1 − x[i,j])      ∀ i ≠ j, i,j clinics     (load grows along a route)
```

## Code
```python
import numpy as np                                                           #: Data.
import matplotlib.pyplot as plt                                              #: Route map.
import pyomo.environ as pyo                                                  #: Import Pyomo.
                                                                             
rng = np.random.default_rng(5)                                               #: Seeded RNG.
nc = 10                                                                      #: Number of clinics; node 0 is the depot.
xy = np.vstack([[50, 50], rng.uniform(0, 100, (nc, 2))])                     #: Depot at the centre, clinics random.
demand = {i: int(d) for i, d in enumerate(rng.integers(2, 10, nc), start=1)} #: Demand per clinic (keys 1..10).
Q, K = 20, 4                                                                 #: Van capacity and fleet size.
V = range(nc + 1)                                                            #: All nodes.
dist = {(i, j): float(np.hypot(*(xy[i] - xy[j]))) for i in V for j in V if i != j}  #: Distances.
                                                                             
m = pyo.ConcreteModel()                                                      #: New model.
m.V = pyo.Set(initialize=V)                                                  #: All nodes.
m.C = pyo.Set(initialize=demand.keys())                                      #: Clinics only.
m.A = pyo.Set(initialize=dist.keys(), dimen=2)                               #: Arcs.
m.x = pyo.Var(m.A, within=pyo.Binary)                                        #: Arc used by some van?
m.q = pyo.Var(m.C, bounds=lambda m, i: (demand[i], Q))                       #: Load after visiting i. Its bounds already encode d[i] ≤ q[i] ≤ Q.
                                                                             
m.dist = pyo.Objective(expr=sum(dist[a] * m.x[a] for a in m.A))              #: Total distance.
m.out_c = pyo.Constraint(m.C, rule=lambda m, i: sum(m.x[i, j] for j in m.V if j != i) == 1)  #: Leave each clinic once.
m.in_c = pyo.Constraint(m.C, rule=lambda m, i: sum(m.x[j, i] for j in m.V if j != i) == 1)   #: Enter each clinic once.
m.depot_balance = pyo.Constraint(expr=sum(m.x[0, j] for j in m.C) == sum(m.x[j, 0] for j in m.C))  #: As many vans return as leave.
m.fleet = pyo.Constraint(expr=sum(m.x[0, j] for j in m.C) <= K)              #: No more than K vans.
                                                                             
@m.Constraint(m.C, m.C)                                                      #: Load-propagation (MTZ-style) for every clinic pair.
def load_flow(m, i, j):                                                      #: Not `load`: that name is reserved by Pyomo blocks (it would clash with the `load()` method).                                                           
    if i == j:                                                               
        return pyo.Constraint.Skip                                           
    return m.q[j] >= m.q[i] + demand[j] - Q * (1 - m.x[i, j])                #: If the van goes i→j, the load at j includes j's demand. Also prevents subtours.
                                                                             
solver = pyo.SolverFactory("highs")                                          
solver.options["time_limit"] = 120                                           #: Safety limit for a harder MILP.
res = solver.solve(m)                                                        
print("Status:", res.solver.termination_condition, f"| distance = {pyo.value(m.dist):.1f}")
                                                                             
succ = {i: j for (i, j) in m.A if pyo.value(m.x[i, j]) > 0.5 and i != 0}     #: Successor map for clinics.
routes = []                                                                  #: Rebuild each route from the depot's outgoing arcs.
for j in m.C:                                                                
    if pyo.value(m.x[0, j]) > 0.5:                                           #: A van starts with depot → j.
        route = [0, j]                                                       
        while route[-1] != 0:                                                
            route.append(succ[route[-1]])                                    #: Follow successors until back at the depot.
        routes.append(route)                                                 
for k, r in enumerate(routes, 1):                                            
    load_k = sum(demand[i] for i in r if i != 0)                             
    print(f"  Van {k}: {' → '.join(map(str, r))}   load {load_k}/{Q}")       
                                                                             
fig, ax = plt.subplots(figsize=(5, 5))                                       #: Plot routes in different colours.
colors = ["#ff2e7e", "#06222e", "#2a9d8f", "#e9a23b"]                        
for k, r in enumerate(routes):                                               
    ax.plot(*xy[r].T, "-", color=colors[k % 4], lw=2)                        
ax.scatter(*xy[1:].T, s=[demand[i] * 15 for i in m.C], color="#06222e", zorder=3)
ax.scatter(*xy[0], marker="s", s=150, color="#ff2e7e", zorder=4)             
ax.set_title("CVRP routes (square = depot)"); fig.tight_layout(); fig.savefig("h02_routes.png", dpi=110)
```

## Understanding the result
Each route's load stays within 20 boxes, and the number of vans is chosen by the optimizer (at most 4). The **load variables q** play two roles at once: they enforce capacity and break subtours, because a cycle that skips the depot would need its load to increase forever. This compact formulation is fine up to roughly 20–30 customers. Research-scale VRPs use branch-and-price or metaheuristics, often with Pyomo for the subproblems.

## Try it yourself
- Add time windows: arrival-time variables with `t[j] ≥ t[i] + travel[i,j] − M(1 − x[i,j])`.
- Add a fixed cost of 50 per van used and see if the fleet shrinks.

@@@ h03
title: Unit Commitment: Scheduling Power Plants Hour by Hour
concepts: on/off and start-up binaries, minimum up-time, ramping, reserve, stacked plot
summary: Decide which generators run each hour and their output to meet demand at minimum cost.
@@@
## Problem
A small grid has three generators and must meet the 24-hour demand below, plus a **10% spinning reserve** (online capacity ≥ 1.1 × demand). Generators have minimum and maximum output, a fuel cost per MWh, a start-up cost, a ramping limit (MW/h) and a minimum up-time. Coal starts the day **on** at 250 MW; the others start **off**.

| Unit | Pmin | Pmax | $/MWh | Start-up $ | Ramp MW/h | Min up (h) |
|---|---|---|---|---|---|---|
| Coal | 150 | 400 | 20 | 2,000 | 100 | 6 |
| Gas CC | 80 | 250 | 35 | 800 | 150 | 3 |
| Peaker | 20 | 150 | 70 | 100 | 150 | 1 |

## Mathematical model
```model
u[g,t] ∈ {0,1} on,  v[g,t] ∈ {0,1} start-up,  p[g,t] ≥ 0 output

minimize   Σ_g Σ_t ( cost[g]·p[g,t] + start[g]·v[g,t] )
s.t.       Σ_g p[g,t] = D[t];      Σ_g Pmax[g]·u[g,t] ≥ 1.1·D[t]
           Pmin[g]·u[g,t] ≤ p[g,t] ≤ Pmax[g]·u[g,t]
           v[g,t] ≥ u[g,t] − u[g,t−1]                            (start-up detection)
           p[g,t] − p[g,t−1] ≤ R[g] + Pmax[g]·(1 − u[g,t−1])     (ramp up), similarly ramp down
           Σ_{τ = t−UT+1..t} v[g,τ] ≤ u[g,t]                       (minimum up-time)
```

## Code
```python
import matplotlib.pyplot as plt                                                 #: Dispatch plot.
import pyomo.environ as pyo                                                     #: Import Pyomo.
                                                                                
D = [310, 290, 280, 285, 300, 360, 450, 540, 600, 630, 650, 660,                #: Hourly demand (MW), hours 1..24.
     655, 640, 620, 610, 630, 690, 700, 670, 600, 500, 420, 350]
G = {"Coal":   dict(pmin=150, pmax=400, c=20, su=2000, ramp=100, ut=6, u0=1, p0=250),  #: Generator data incl. initial state u0, p0.
     "GasCC":  dict(pmin=80,  pmax=250, c=35, su=800,  ramp=150, ut=3, u0=0, p0=0),
     "Peaker": dict(pmin=20,  pmax=150, c=70, su=100,  ramp=150, ut=1, u0=0, p0=0)}
                                                                                
m = pyo.ConcreteModel()                                                         #: New model.
m.G = pyo.Set(initialize=G.keys())                                              #: Generators.
m.T = pyo.RangeSet(1, 24)                                                       #: Hours.
m.u = pyo.Var(m.G, m.T, within=pyo.Binary)                                      #: On/off status.
m.v = pyo.Var(m.G, m.T, within=pyo.Binary)                                      #: Start-up indicator.
m.p = pyo.Var(m.G, m.T, within=pyo.NonNegativeReals)                            #: Output (MW).
                                                                                
def prev_u(m, g, t):                                                            #: Status in the previous hour, using the initial condition at t = 1.
    return G[g]["u0"] if t == 1 else m.u[g, t - 1]                              
def prev_p(m, g, t):                                                            #: Output in the previous hour.
    return G[g]["p0"] if t == 1 else m.p[g, t - 1]                              
                                                                                
m.cost = pyo.Objective(expr=sum(G[g]["c"] * m.p[g, t] + G[g]["su"] * m.v[g, t] for g in m.G for t in m.T))  #: Fuel + start-up cost.
m.demand = pyo.Constraint(m.T, rule=lambda m, t: sum(m.p[g, t] for g in m.G) == D[t - 1])  #: Power balance.
m.reserve = pyo.Constraint(m.T, rule=lambda m, t: sum(G[g]["pmax"] * m.u[g, t] for g in m.G) >= 1.1 * D[t - 1])  #: Spinning reserve.
m.pmin = pyo.Constraint(m.G, m.T, rule=lambda m, g, t: m.p[g, t] >= G[g]["pmin"] * m.u[g, t])  #: If on, at least Pmin.
m.pmax = pyo.Constraint(m.G, m.T, rule=lambda m, g, t: m.p[g, t] <= G[g]["pmax"] * m.u[g, t])  #: If off, zero; if on, at most Pmax.
m.startup = pyo.Constraint(m.G, m.T, rule=lambda m, g, t: m.v[g, t] >= m.u[g, t] - prev_u(m, g, t))  #: Off → on forces v = 1.
m.ramp_up = pyo.Constraint(m.G, m.T, rule=lambda m, g, t:                       #: Ramp-up limit (relaxed in the start-up hour by the big-M term).
    m.p[g, t] - prev_p(m, g, t) <= G[g]["ramp"] + G[g]["pmax"] * (1 - prev_u(m, g, t)))
m.ramp_dn = pyo.Constraint(m.G, m.T, rule=lambda m, g, t:                       #: Ramp-down limit (relaxed when shutting down).
    prev_p(m, g, t) - m.p[g, t] <= G[g]["ramp"] + G[g]["pmax"] * (1 - m.u[g, t]))
                                                                                
@m.Constraint(m.G, m.T)                                                         #: Minimum up-time.
def min_up(m, g, t):                                                            
    window = [tau for tau in range(t - G[g]["ut"] + 1, t + 1) if tau >= 1]      #: Hours in the last UT hours (clipped at hour 1).
    return sum(m.v[g, tau] for tau in window) <= m.u[g, t]                      #: Any start-up within the window forces the unit to still be on.
                                                                                
pyo.SolverFactory("highs").solve(m)                                             #: Solve.
print(f"Total cost: ${pyo.value(m.cost):,.0f}")                                 
for g in m.G:                                                                   #: On/off pattern as a compact string.
    pattern = "".join("█" if pyo.value(m.u[g, t]) > 0.5 else "·" for t in m.T)  
    starts = sum(round(pyo.value(m.v[g, t])) for t in m.T)                      
    print(f"  {g:7s} {pattern}  starts={starts}")                               
                                                                                
fig, ax = plt.subplots(figsize=(7, 3.6))                                        #: Stacked dispatch chart.
hours = list(m.T)                                                               
ax.stackplot(hours, *[[pyo.value(m.p[g, t]) for t in m.T] for g in m.G],        
             labels=list(m.G), colors=["#06222e", "#9bb7c4", "#ff2e7e"])        
ax.plot(hours, D, "k--", lw=1, label="demand")                                  
ax.set_xlabel("hour"); ax.set_ylabel("MW"); ax.legend(loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig("h03_dispatch.png", dpi=110)                    
```

## Understanding the result
Coal (cheapest) runs all 24 hours as the base load. The gas plant starts at hour 7, ahead of the morning ramp, because demand climbs faster than coal's 100 MW/h ramp and the reserve rule needs more online capacity. The expensive peaker runs through the daytime plateau. Then a subtle optimum: at hour 23 the gas unit shuts down and the peaker is **started just to supply reserve**. Coal alone (400 MW) cannot cover 1.1 × 420 = 462 MW, and a cheap peaker start beats keeping gas online. Optimizers find such non-obvious moves; your job is to check that they are physically sensible. Unit commitment is a flagship application of MILP in power systems research, and the formulation pieces (status/start-up binaries, ramping, minimum up-time windows) carry over to manufacturing machines and HVAC systems.

## Try it yourself
- Add a minimum **down**-time: Σ_{τ=t−DT+1..t} w[g,τ] ≤ 1 − u[g,t] with shut-down binaries w.
- Add a carbon price of $30/t with emission factors 1.0 (coal), 0.4 (gas), 0.6 (peaker) t/MWh.

@@@ h04
title: Two-Stage Stochastic Capacity Planning with Scenario Blocks
concepts: Block indexed by scenarios, first- vs second-stage variables, fix(), EV solution, VSS, EVPI
summary: Choose capacity before demand is known; quantify the value of modeling uncertainty.
@@@
## Problem
A manufacturer must choose its production **capacity K** now (cost **$25 per unit** of capacity). Next season, demand *D* is uncertain and **skewed**: five equally likely scenarios of **150, 200, 250, 400 and 600** units (mean 320, median 250). Once demand is known, it produces in-house up to K (**$30/unit**), can **outsource** any amount (**$80/unit**), and sells at **$100/unit**. Unmet demand is lost.

Find the capacity that maximizes expected profit, and compute two research metrics: the **Value of the Stochastic Solution (VSS)** and the **Expected Value of Perfect Information (EVPI)**.

## Mathematical model
```model
First stage:   K ≥ 0
Second stage (each scenario s):  y_s (in-house) ≤ K,   o_s (outsourced),   y_s + o_s ≤ D_s

maximize   −25K + Σ_s π_s·( 100(y_s + o_s) − 30y_s − 80o_s )
```

## Code
```python
import pyomo.environ as pyo                                                     #: Import Pyomo.
                                                                                
scen = {"s1": 150, "s2": 200, "s3": 250, "s4": 400, "s5": 600}                   #: Demand per scenario (right-skewed).
prob = {s: 1 / len(scen) for s in scen}                                         #: Equal probabilities.
CK, CY, CO, PRICE = 25, 30, 80, 100                                             #: Capacity, in-house, outsource cost, and price.
                                                                                
def scenario_block(b, s):                                                       #: A **Block rule**: builds a sub-model `b` for scenario s.
    m = b.model()                                                               #: `b.model()` returns the top-level model, to reach first-stage variable K.
    b.y = pyo.Var(within=pyo.NonNegativeReals)                                  #: In-house production in this scenario.
    b.o = pyo.Var(within=pyo.NonNegativeReals)                                  #: Outsourced units in this scenario.
    b.cap = pyo.Constraint(expr=b.y <= m.K)                                     #: Second stage is limited by the first-stage decision.
    b.dem = pyo.Constraint(expr=b.y + b.o <= m.D[s])                            #: Cannot sell more than demand.
    b.profit = pyo.Expression(expr=PRICE * (b.y + b.o) - CY * b.y - CO * b.o)   #: Scenario operating profit.
                                                                                
def build(demands, probs):                                                      #: Builds the extensive form for any scenario data (reused below).
    m = pyo.ConcreteModel()                                                     
    m.S = pyo.Set(initialize=demands.keys())                                    #: Scenario set.
    m.D = pyo.Param(m.S, initialize=demands)                                    #: Demand per scenario.
    m.pr = pyo.Param(m.S, initialize=probs)                                     #: Probability per scenario.
    m.K = pyo.Var(within=pyo.NonNegativeReals)                                  #: **First-stage** variable: one value for all scenarios (non-anticipative).
    m.scen = pyo.Block(m.S, rule=scenario_block)                                #: One Block per scenario: `m.scen["s3"].y` etc.
    m.obj = pyo.Objective(expr=-CK * m.K + sum(m.pr[s] * m.scen[s].profit for s in m.S), sense=pyo.maximize)  #: Expected profit = −capacity cost + Σ probability × scenario profit.
    return m                                                                    
                                                                                
solver = pyo.SolverFactory("highs")                                             
                                                                                
sp = build(scen, prob); solver.solve(sp)                                              #: 1) Stochastic program (recourse problem, RP).
RP, K_sp = pyo.value(sp.obj), pyo.value(sp.K)                                   
print(f"Stochastic solution: K = {K_sp:.0f}, expected profit = {RP:,.0f}")      
for s in sp.S:                                                                  
    b = sp.scen[s]                                                              
    print(f"  {s}: demand {scen[s]:3d}  in-house {pyo.value(b.y):4.0f}  outsourced {pyo.value(b.o):4.0f}")
                                                                                
mean_d = sum(prob[s] * scen[s] for s in scen)                                   #: 2) Expected-value (EV) problem: plan for average demand.
ev = build({"mean": mean_d}, {"mean": 1.0}); solver.solve(ev)                   #: A single "scenario" with probability 1.
K_ev = pyo.value(ev.K)                                                          
                                                                                
eev = build(scen, prob)                                                         #: 3) EEV: evaluate the EV capacity against the real scenarios.
eev.K.fix(K_ev)                                                                 #: **fix()** freezes a variable at a value; the solver treats it as a constant.
solver.solve(eev); EEV = pyo.value(eev.obj)                                     
                                                                                
WS = 0                                                                          #: 4) Wait-and-see (WS): perfect foresight for each scenario.
for s in scen:                                                                  
    ws = build({s: scen[s]}, {s: 1.0}); solver.solve(ws)                        #: Plan as if scenario s were certain.
    WS += prob[s] * pyo.value(ws.obj)                                           #: Weight each perfect-foresight profit by its probability.
                                                                                
print(f"EV plan: K = {K_ev:.0f} (plans for mean demand {mean_d:.0f})")         
print(f"RP  (stochastic)        = {RP:9,.0f}")                                  
print(f"EEV (mean-value plan)   = {EEV:9,.0f}")                                 
print(f"WS  (perfect foresight) = {WS:9,.0f}")                                  
print(f"VSS  = RP − EEV = {RP - EEV:,.0f}   ← value of modeling uncertainty")   #: For maximization: VSS = RP − EEV ≥ 0.
print(f"EVPI = WS − RP  = {WS - RP:,.0f}   ← most you should pay for a perfect forecast")  #: EVPI = WS − RP ≥ 0.
```

## Understanding the result
Hand-checking the stochastic answer: one more unit of capacity costs $25 and saves $50 (in-house $30 vs outsourcing $80) in every scenario whose demand exceeds K. So capacity pays while P(D > K) > 25/50 = 0.5. That puts K at the **median** demand (250) rather than the mean (320). Planning for the mean builds too much capacity, and **VSS** measures exactly what that mistake costs. **EVPI** caps what a better demand forecast (e.g., an ML model) could ever be worth.

**Blocks** are Pyomo's way to build structured, repeated sub-models: one per scenario, plant, time period or neural-network layer. Decomposition tools (mpi-sppy, Benders, progressive hedging) work on exactly this structure.

## Try it yourself
- Use unequal probabilities (0.1, 0.2, 0.4, 0.2, 0.1) and check that K moves to the new median.
- Add a risk measure: maximize expected profit − λ·CVaR (Rockafellar–Uryasev linearization).

@@@ h05
title: Job-Shop Scheduling with Generalized Disjunctive Programming (GDP)
concepts: pyomo.gdp, Disjunct, Disjunction, TransformationFactory("gdp.bigm"), makespan, Gantt chart
summary: Schedule operations on machines with logical either-or constraints written directly as disjunctions.
@@@
## Problem
Three jobs each consist of operations that must run **in a given order** on specific machines (times in hours):

| Job | Operation 1 | Operation 2 | Operation 3 |
|---|---|---|---|
| J1 | M1 (3) | M2 (2) | M3 (2) |
| J2 | M1 (2) | M3 (1) | M2 (4) |
| J3 | M2 (4) | M3 (3) | – |

A machine processes one operation at a time. Minimize the **makespan** (time when the last job finishes). Write the "one at a time" rule as logical **disjunctions** using Pyomo.GDP.

## Mathematical model
```model
s[o] = start of operation o,   C_max = makespan

minimize   C_max
s.t.       s[o_next] ≥ s[o] + p[o]          (job precedence)
           C_max ≥ s[o] + p[o]               ∀ o
           [ s[a] + p[a] ≤ s[b] ]  ∨  [ s[b] + p[b] ≤ s[a] ]     ∀ pairs a,b on the same machine
```

## Code
```python
import itertools                                                             #: Pairs of operations.
import matplotlib.pyplot as plt                                              #: Gantt chart.
import pyomo.environ as pyo                                                  #: Core Pyomo.
from pyomo.gdp import Disjunct, Disjunction                                  #: GDP components live in `pyomo.gdp`.
                                                                             
jobs = {"J1": [("M1", 3), ("M2", 2), ("M3", 2)],                             #: Each job: ordered list of (machine, duration).
        "J2": [("M1", 2), ("M3", 1), ("M2", 4)],
        "J3": [("M2", 4), ("M3", 3)]}
ops = {(j, k): md for j, seq in jobs.items() for k, md in enumerate(seq)}    #: Operation id (job, position) → (machine, duration).
H = sum(d for _, d in ops.values())                                          #: Horizon: total work is a safe upper bound for any start time.
                                                                             
m = pyo.ConcreteModel()                                                      #: New model.
m.O = pyo.Set(initialize=ops.keys(), dimen=2)                                #: Operations.
m.s = pyo.Var(m.O, bounds=(0, H))                                            #: Start times. **Bounds matter**: gdp.bigm derives its big-M values from them.
m.Cmax = pyo.Var(bounds=(0, H))                                              #: Makespan.
m.obj = pyo.Objective(expr=m.Cmax)                                           #: Minimize it.
                                                                             
m.prec = pyo.ConstraintList()                                                #: A **ConstraintList** collects constraints added one by one with `.add()`.
for j, seq in jobs.items():                                                  
    for k in range(len(seq) - 1):                                            
        m.prec.add(m.s[j, k + 1] >= m.s[j, k] + seq[k][1])                   #: Next operation of the job starts after the previous finishes.
    m.prec.add(m.Cmax >= m.s[j, len(seq) - 1] + seq[-1][1])                  #: Makespan ≥ completion of each job's last operation.
                                                                             
pairs = [(a, b) for a, b in itertools.combinations(ops, 2) if ops[a][0] == ops[b][0]]  #: Pairs of operations sharing a machine.
m.P = pyo.RangeSet(0, len(pairs) - 1)                                        #: Index for those pairs.
                                                                             
@m.Disjunct(m.P, [0, 1])                                                     #: Two Disjuncts per pair: index 0 = "a before b", 1 = "b before a".
def order(d, i, which):                                                      #: Rule receives the Disjunct block `d` (a mini-model) and the indices.
    a, b = pairs[i]                                                          
    first, second = (a, b) if which == 0 else (b, a)                         
    d.c = pyo.Constraint(expr=m.s[first] + ops[first][1] <= m.s[second])     #: Constraint that holds **only if** this Disjunct is selected.
                                                                             
@m.Disjunction(m.P)                                                          #: Exactly one of the two Disjuncts must be true for each pair.
def no_overlap(m, i):                                                        
    return [m.order[i, 0], m.order[i, 1]]                                    #: Return the list of alternative Disjuncts.
                                                                             
pyo.TransformationFactory("gdp.bigm").apply_to(m)                            #: Reformulate the logic into a MILP with binaries and big-M constraints. Try "gdp.hull" too.
pyo.SolverFactory("highs").solve(m)                                          #: Solve the transformed model.
                                                                             
print("Makespan:", round(pyo.value(m.Cmax), 2), "hours")                     
for (j, k) in sorted(m.O, key=lambda o: pyo.value(m.s[o])):                  #: Print operations in start-time order.
    mach, d = ops[j, k]                                                      
    print(f"  {j} op{k + 1} on {mach}: {pyo.value(m.s[j, k]):4.1f} → {pyo.value(m.s[j, k]) + d:4.1f}")
for i in m.P:                                                                #: Read which logical branch was chosen for each machine conflict.
    a, b = pairs[i]                                                          
    a_first = pyo.value(m.order[i, 0].indicator_var)                         #: Each Disjunct has a Boolean `indicator_var` (True = selected).
    first, second = (a, b) if a_first else (b, a)                            
    print(f"  on {ops[a][0]}: {first[0]} op{first[1] + 1} before {second[0]} op{second[1] + 1}")
                                                                             
fig, ax = plt.subplots(figsize=(7, 2.6))                                     #: Gantt chart: one row per machine.
colors = {"J1": "#06222e", "J2": "#ff2e7e", "J3": "#9bb7c4"}                 
for (j, k), (mach, d) in ops.items():                                        
    ax.barh(mach, d, left=pyo.value(m.s[j, k]), color=colors[j], edgecolor="white")
    ax.text(pyo.value(m.s[j, k]) + d / 2, mach, j, ha="center", va="center", color="white", fontsize=8)
ax.invert_yaxis(); ax.set_xlabel("hours"); ax.set_title("Job-shop Gantt chart")
fig.tight_layout(); fig.savefig("h05_gantt.png", dpi=110)                    
```

## Understanding the result
The optimal makespan is **11 hours**. GDP lets you write *what* the logic is ([a before b] ∨ [b before a]) and leave *how* to encode it to a transformation: `gdp.bigm` (compact) or `gdp.hull` (tighter, larger). The same model can also be solved with logic-based algorithms (`SolverFactory("gdpopt")`). This separation of modeling from reformulation is the core idea of the Pyomo.GDP research paper (Research Example R6).

## Try it yourself
- Swap `"gdp.bigm"` for `"gdp.hull"` and compare the number of constraints (`m.nconstraints()`).
- Add release dates per job and machine maintenance windows (another disjunction per machine).

@@@ h06
title: Operating-Room Surgery Scheduling: A Healthcare MILP
concepts: assignment to room-days, overtime variables, priority deadlines, surgeon linking binaries, deferral penalties
summary: Assign elective surgeries to operating rooms over a week, minimizing overtime and delays.
@@@
## Problem
A hospital has **2 operating rooms (ORs)** over **3 days**, each with **6 regular hours** per day. Up to **2 overtime hours** per OR-day are allowed at a cost of **$1,000/hour**. Twelve surgeries are waiting (duration includes cleaning). **Urgent** surgeries must be done by day 2; others may be **deferred** to next week at a penalty (urgent: not allowed; normal: $1,500; low: $500). Each surgeon can work in **only one OR per day**. Minimize overtime cost + deferral penalties + a small preference for earlier days.

## Mathematical model
```model
x[s,r,d] ∈ {0,1} (surgery s in OR r on day d),  defer[s] ∈ {0,1},  ot[r,d] ∈ [0,2],  z[k,r,d] ∈ {0,1}

minimize   1000·Σ ot + Σ_s pen[s]·defer[s] + 10·Σ d·x[s,r,d]
s.t.       Σ_(r,d) x[s,r,d] + defer[s] = 1                          ∀ s
           Σ_s dur[s]·x[s,r,d] ≤ 6 + ot[r,d]                         ∀ r,d
           x[s,r,d] = 0 for d > 2 if s urgent;   defer[s] = 0 if urgent
           x[s,r,d] ≤ z[surgeon(s),r,d],   Σ_r z[k,r,d] ≤ 1           (one room per surgeon per day)
```

## Code
```python
import pandas as pd                                                              #: Surgery list as a table.
import pyomo.environ as pyo                                                      #: Import Pyomo.
                                                                                 
surg = pd.DataFrame({                                                            #: Waiting list: id, surgeon, duration (h), priority.
    "id":       ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10", "S11", "S12"],
    "surgeon":  ["Rao", "Rao", "Kim", "Kim", "Kim", "Lee", "Lee", "Diaz", "Diaz", "Rao", "Lee", "Diaz"],
    "dur":      [3.5, 2.0, 4.0, 1.5, 3.0, 5.0, 2.5, 3.0, 2.0, 4.5, 3.5, 6.0],
    "priority": ["urgent", "normal", "urgent", "low", "normal", "urgent", "low", "normal", "low", "normal", "normal", "low"],
}).set_index("id")                                                               #: Index by surgery id for easy lookups.
PEN = {"urgent": None, "normal": 1500, "low": 500}                               #: Deferral penalty (None = not allowed).
                                                                                 
m = pyo.ConcreteModel()                                                          #: New model.
m.S = pyo.Set(initialize=surg.index)                                             #: Surgeries.
m.R = pyo.Set(initialize=["OR1", "OR2"])                                         #: Rooms.
m.D = pyo.RangeSet(1, 3)                                                         #: Days.
m.K = pyo.Set(initialize=surg["surgeon"].unique())                               #: Surgeons.
m.x = pyo.Var(m.S, m.R, m.D, within=pyo.Binary)                                  #: Assignment.
m.defer = pyo.Var(m.S, within=pyo.Binary)                                        #: Postponed to next week?
m.ot = pyo.Var(m.R, m.D, bounds=(0, 2))                                          #: Overtime hours, at most 2.
m.z = pyo.Var(m.K, m.R, m.D, within=pyo.Binary)                                  #: Surgeon k works in room r on day d?
                                                                                 
for s in m.S:                                                                    #: Priority rules by **fixing** variables before solving.
    if surg.loc[s, "priority"] == "urgent":                                      
        m.defer[s].fix(0)                                                        #: Urgent cases cannot be deferred...
        for r in m.R:                                                            
            m.x[s, r, 3].fix(0)                                                  #: ...and must be done on day 1 or 2.
                                                                                 
m.obj = pyo.Objective(expr=                                                      #: Weighted objective.
    1000 * sum(m.ot[r, d] for r in m.R for d in m.D)                             #: Overtime cost.
    + sum(PEN[surg.loc[s, "priority"]] * m.defer[s] for s in m.S if PEN[surg.loc[s, "priority"]])  #: Deferral penalties.
    + 10 * sum(d * m.x[s, r, d] for s in m.S for r in m.R for d in m.D))         #: Mild preference for earlier days.
                                                                                 
m.once = pyo.Constraint(m.S, rule=lambda m, s: sum(m.x[s, r, d] for r in m.R for d in m.D) + m.defer[s] == 1)  #: Scheduled once, or deferred.
m.time = pyo.Constraint(m.R, m.D, rule=lambda m, r, d:                           #: Room-day capacity with overtime.
    sum(surg.loc[s, "dur"] * m.x[s, r, d] for s in m.S) <= 6 + m.ot[r, d])
m.link = pyo.Constraint(m.S, m.R, m.D, rule=lambda m, s, r, d: m.x[s, r, d] <= m.z[surg.loc[s, "surgeon"], r, d])  #: Surgery in (r, d) means its surgeon is in (r, d).
m.one_room = pyo.Constraint(m.K, m.D, rule=lambda m, k, d: sum(m.z[k, r, d] for r in m.R) <= 1)  #: A surgeon cannot be in two rooms on the same day.
                                                                                 
pyo.SolverFactory("highs").solve(m)                                              #: Solve.
                                                                                 
print(f"Objective: {pyo.value(m.obj):,.0f}")                                     
for d in m.D:                                                                    #: Print the schedule day by day.
    for r in m.R:                                                                
        cases = [s for s in m.S if pyo.value(m.x[s, r, d]) > 0.5]                
        hrs = sum(surg.loc[s, "dur"] for s in cases)                             
        detail = ", ".join(f"{s}({surg.loc[s, 'surgeon']},{surg.loc[s, 'dur']}h)" for s in cases)
        print(f"  Day {d} {r}: {hrs:4.1f} h  OT {pyo.value(m.ot[r, d]):3.1f}  | {detail}")
print("Deferred:", [f"{s} ({surg.loc[s, 'priority']})" for s in m.S if pyo.value(m.defer[s]) > 0.5] or "none")
```

## Understanding the result
Demand is 40.5 surgical hours against only 36 regular hours. The model must choose between overtime and deferral. It defers **S12** (low priority, 6 h) for a $500 penalty instead of buying at least 4.5 overtime hours at $1,000 each, then packs everything else into regular time while respecting surgeon conflicts. All three urgent cases (S01, S03, S06) are done on day 1 or 2, as required. Two techniques worth noting: **fixing variables** to encode hard eligibility rules (cleaner than extra constraints and shrinks the model in presolve), and **linking binaries** `z` that turn "a surgeon cannot be in two places" into linear constraints.

## Try it yourself
- Durations are uncertain: add a 15% buffer (`1.15 * dur`) and compare overtime.
- Add a downstream ICU-bed limit: at most 2 surgeries needing ICU per day.

@@@ h07
title: Optimal Epidemic Control with pyomo.dae
concepts: pyomo.dae, ContinuousSet, DerivativeVar, collocation discretization, integral cost via an extra state, Ipopt
summary: Choose a time-varying vaccination rate that minimizes infections plus intervention cost in an SIR model.
@@@
## Problem
An SIR epidemic model (fractions of the population: Susceptible, Infected, Recovered) evolves as

dS/dt = −βSI − u(t)S,  dI/dt = βSI − γI,  dR/dt = γI + u(t)S

with β = 0.3/day, γ = 0.1/day, S(0) = 0.99, I(0) = 0.01 over **160 days**. The control *u(t)* ∈ [0, 0.05] is the daily vaccination rate of susceptibles. Minimize **∫ (I(t) + 2·u(t)²) dt**: infections plus a quadratic cost of intervention. Compare with no control.

## Mathematical model
```model
minimize   J(T)     where   dJ/dt = I + 2u²,  J(0) = 0
s.t.       the SIR ODEs above,   0 ≤ u(t) ≤ 0.05,   t ∈ [0, 160]
Discretize with orthogonal collocation → a large sparse NLP → Ipopt.
```

## Code
```python
import matplotlib.pyplot as plt                                                 #: Plots.
import pyomo.environ as pyo                                                     #: Core Pyomo.
from pyomo.dae import ContinuousSet, DerivativeVar                              #: Differential-equation components.
                                                                                
BETA, GAMMA, T_END, UMAX = 0.3, 0.1, 160, 0.05                                  #: Epidemic parameters and control limit.
                                                                                
def build(control=True):                                                        #: Builds the controlled or uncontrolled model.
    m = pyo.ConcreteModel()                                                     
    m.t = ContinuousSet(bounds=(0, T_END))                                      #: A **continuous** time domain from 0 to 160 days.
    m.S = pyo.Var(m.t, bounds=(0, 1))                                           #: State variables indexed by continuous time.
    m.I = pyo.Var(m.t, bounds=(0, 1))                                           
    m.R = pyo.Var(m.t, bounds=(0, 1))                                           
    m.J = pyo.Var(m.t)                                                          #: Accumulated cost (integral) as an extra state.
    m.u = pyo.Var(m.t, bounds=(0, UMAX))                                        #: Control: vaccination rate between 0 and 0.05 per day.
    m.dS = DerivativeVar(m.S, wrt=m.t)                                          #: **DerivativeVar**: dS/dt, a variable linked to S by the discretization.
    m.dI = DerivativeVar(m.I, wrt=m.t)                                          
    m.dR = DerivativeVar(m.R, wrt=m.t)                                          
    m.dJ = DerivativeVar(m.J, wrt=m.t)                                          
                                                                                
    m.ode_S = pyo.Constraint(m.t, rule=lambda m, t: m.dS[t] == -BETA * m.S[t] * m.I[t] - m.u[t] * m.S[t])  #: ODEs written as constraints at every time point.
    m.ode_I = pyo.Constraint(m.t, rule=lambda m, t: m.dI[t] == BETA * m.S[t] * m.I[t] - GAMMA * m.I[t])
    m.ode_R = pyo.Constraint(m.t, rule=lambda m, t: m.dR[t] == GAMMA * m.I[t] + m.u[t] * m.S[t])
    m.ode_J = pyo.Constraint(m.t, rule=lambda m, t: m.dJ[t] == m.I[t] + 2 * m.u[t] ** 2)  #: Running cost integrand.
                                                                                
    m.S[0].fix(0.99); m.I[0].fix(0.01); m.R[0].fix(0.0); m.J[0].fix(0.0)        #: Initial conditions by fixing the states at t = 0.
                                                                                
    disc = pyo.TransformationFactory("dae.collocation")                        #: Discretization transformation (Radau collocation).
    disc.apply_to(m, wrt=m.t, nfe=80, ncp=3, scheme="LAGRANGE-RADAU")           #: 80 finite elements × 3 collocation points each.
    if control:                                                                 
        disc.reduce_collocation_points(m, var=m.u, ncp=1, contset=m.t)          #: Keep the control piecewise-constant per element (more realistic, better conditioned).
    else:                                                                       
        m.u.fix(0)                                                              #: Baseline: fixing u = 0 everywhere turns the optimizer into a simulator.
                                                                                
    m.obj = pyo.Objective(expr=m.J[T_END])                                      #: Minimize the cost accumulated by the final time.
    for t in m.t:                                                               #: Initial guess for every state. Without it Ipopt starts from 0 and can fail.
        m.S[t] = 0.99 - 0.5 * t / T_END; m.I[t] = 0.05; m.R[t] = 0.5 * t / T_END  #: Rough epidemic shape.
        m.J[t] = 0.05 * t                                                       #: The cost grows roughly linearly. (Leaving J at 0 makes this solve fail!)
    return m                                                                    
                                                                                
results = {}                                                                    
for label, ctrl in [("no control", False), ("optimal control", True)]:          
    mdl = build(ctrl)                                                           
    res = pyo.SolverFactory("ipopt").solve(mdl)                                 #: One NLP with thousands of variables.
    tt = sorted(mdl.t)                                                          #: Discretization points.
    I = [pyo.value(mdl.I[t]) for t in tt]                                       
    results[label] = (tt, I, [pyo.value(mdl.u[t]) for t in tt])                 
    peak = max(I)                                                               
    print(f"{label:15s} status={res.solver.termination_condition}  peak infected={peak:.1%} "
          f"on day {tt[I.index(peak)]:.0f}  cost J={pyo.value(mdl.obj):.2f}  final S={pyo.value(mdl.S[T_END]):.2f}")
                                                                                
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2))                            #: Infection curves and control profile.
for label, color in [("no control", "#888"), ("optimal control", "#ff2e7e")]:  
    tt, I, u = results[label]                                                   
    a1.plot(tt, I, color=color, lw=2, label=label)                              
a1.set_title("Infected fraction I(t)"); a1.set_xlabel("day"); a1.legend(fontsize=8)
tt, _, u = results["optimal control"]                                           
a2.step(tt, u, color="#06222e", where="post"); a2.set_title("Vaccination rate u(t)"); a2.set_xlabel("day")
fig.tight_layout(); fig.savefig("h07_sir.png", dpi=110)                         
```

## Understanding the result
Optimal control vaccinates hard **early** (at the upper bound), before the outbreak takes off, then relaxes once susceptibles are depleted. The infection peak falls from **34% to about 15%**, and the total cost J (infection-days plus control effort) drops by more than half. **pyomo.dae** lets you write ODEs almost exactly as on paper. A transformation then turns the infinite-dimensional problem into a finite NLP. The same pattern serves chemical reactor control, pharmacokinetic dosing, battery thermal management and trajectory optimization.

## Try it yourself
- Add a hospital-capacity constraint I(t) ≤ 0.10 for all t and see how the control changes.
- Switch to `dae.finite_difference` with `scheme="BACKWARD"` and compare results with nfe = 160.

@@@ h08
title: Robust Production Planning (Bertsimas–Sim Budget of Uncertainty)
concepts: robust counterpart via duality, auxiliary variables, mutable Γ, Monte Carlo evaluation
summary: Protect a production plan against uncertain resource usage and measure the price of robustness.
@@@
## Problem
A plant makes 4 products using 3 resources. The nominal resource use per unit is known, but each coefficient may deviate **up to 15% above nominal**. The planner wants a plan whose constraints stay feasible if **up to Γ coefficients per constraint** hit their worst case (Bertsimas & Sim, 2004). Solve for Γ = 0, 1, 2, 3, 4 and then estimate, by **Monte Carlo simulation** of random deviations, how often each plan actually violates a resource limit. That gives the **price of robustness** curve.

## Mathematical model
```model
Nominal:   max Σ_j c_j x_j   s.t.  Σ_j a_ij x_j ≤ b_i,  x ≥ 0
Robust (Γ_i protected deviations â_ij = 0.15·a_ij):
           Σ_j a_ij x_j + Γ·z_i + Σ_j p_ij ≤ b_i
           z_i + p_ij ≥ â_ij · x_j,    z_i, p_ij ≥ 0              (dual of the inner worst-case problem)
```

## Code
```python
import numpy as np                                                            #: Monte Carlo simulation.
import pyomo.environ as pyo                                                   #: Import Pyomo.
                                                                              
c = [12, 15, 10, 18]                                                          #: Profit per unit of each product.
a = np.array([[2.0, 3.0, 1.5, 4.0],                                           #: Nominal resource use (rows = resources).
              [1.0, 2.0, 2.5, 1.5],
              [3.0, 1.0, 2.0, 2.5]])
b = [100, 80, 110]                                                            #: Resource availability.
DEV = 0.15                                                                    #: Maximum relative deviation.
I, J = range(3), range(4)                                                     
                                                                              
m = pyo.ConcreteModel()                                                       #: New model.
m.x = pyo.Var(J, within=pyo.NonNegativeReals)                                 #: Production quantities (indexed by a Python range).
m.z = pyo.Var(I, within=pyo.NonNegativeReals)                                 #: Dual variable of the budget constraint, one per resource.
m.p = pyo.Var(I, J, within=pyo.NonNegativeReals)                              #: Dual variables of the per-coefficient bounds.
m.Gamma = pyo.Param(mutable=True, initialize=0)                               #: Budget of uncertainty Γ, changed in the loop.
m.profit = pyo.Objective(expr=sum(c[j] * m.x[j] for j in J), sense=pyo.maximize)  #: Maximize profit.
                                                                              
m.robust = pyo.Constraint(I, rule=lambda m, i:                                #: Robust counterpart of each resource constraint.
    sum(a[i, j] * m.x[j] for j in J) + m.Gamma * m.z[i] + sum(m.p[i, j] for j in J) <= b[i])
m.prot = pyo.Constraint(I, J, rule=lambda m, i, j: m.z[i] + m.p[i, j] >= DEV * a[i, j] * m.x[j])  #: Protection terms (from LP duality).
                                                                              
rng = np.random.default_rng(0)                                                #: Seeded simulation.
N = 20000                                                                     #: Number of random scenarios.
scen = a[None] * (1 + DEV * rng.uniform(0, 1, (N, 3, 4)) * (rng.uniform(0, 1, (N, 3, 4)) < 0.5))  #: Each coefficient deviates with prob. 0.5, by a uniform amount up to 15%.
                                                                              
solver = pyo.SolverFactory("highs")                                           
print(" Γ   profit   plan (x1..x4)                violation rate")           
for G in [0, 1, 2, 3, 4]:                                                     #: Sweep Γ.
    m.Gamma = G                                                               #: Update the mutable Param.
    solver.solve(m)                                                           
    x = np.array([pyo.value(m.x[j]) for j in J])                              #: Optimal plan as a NumPy vector.
    usage = scen @ x                                                          #: Resource use in every scenario: shape (N, 3).
    viol = np.mean((usage > np.array(b) + 1e-9).any(axis=1))                  #: Fraction of scenarios where *any* resource is exceeded.
    print(f" {G}   {pyo.value(m.profit):6.1f}   {np.round(x, 1) + 0.0!s:28s} {viol:6.1%}")  #: `+ 0.0` turns -0.0 into 0.0 for clean printing.
```

## Understanding the result
At Γ = 0 (nominal plan) the constraints are tight, so random deviations break them most of the time. Each extra unit of Γ trades a little profit for a large drop in violation probability: the **price of robustness**. Typically Γ = 1–2 already removes most violations while keeping most of the profit, which is the central insight of Bertsimas & Sim. The model stays an LP thanks to **duality**: the inner "worst case" maximization is replaced by its dual (variables z, p).

## Try it yourself
- Allow deviations in both directions (±15%) and check the results are identical. Why?
- Replace the budget set with an ellipsoid (‖deviation‖₂ ≤ Ω); the robust counterpart becomes a second-order cone constraint you can give Ipopt.

@@@ h09
title: The Pooling Problem: Local vs Global Optimization (Haverly)
concepts: bilinear constraints, nonconvexity, multi-start Ipopt, global solver Couenne, solver comparison
summary: A small refinery blending model where local solvers get stuck. See why global optimization matters.
@@@
## Problem
The classic **Haverly pooling problem**. Crudes A (3% sulfur, $6/bbl) and B (1% sulfur, $16/bbl) must be mixed in a **pool** before being blended with crude C (2% sulfur, $10/bbl) into two products:

- **Product X**: sells at $9/bbl, at most 100 bbl demand, sulfur ≤ 2.5%
- **Product Y**: sells at $15/bbl, at most 200 bbl demand, sulfur ≤ 1.5%

The pool's sulfur quality *q* is unknown: it depends on the A/B mix. That makes **quality × flow** terms bilinear and the problem **nonconvex**. Maximize profit with a local solver from many starting points, then with a global solver.

## Mathematical model
```model
Flows: A, B (into pool), px, py (pool → X, Y), cx, cy (C → X, Y),  pool quality q

maximize   9(px + cx) + 15(py + cy) − 6A − 16B − 10(cx + cy)
s.t.       A + B = px + py                         (pool mass balance)
           3A + 1B = q·(px + py)                   (pool sulfur balance: bilinear)
           q·px + 2cx ≤ 2.5·(px + cx)              (X spec: bilinear)
           q·py + 2cy ≤ 1.5·(py + cy)              (Y spec: bilinear)
           px + cx ≤ 100,   py + cy ≤ 200,   1 ≤ q ≤ 3
```

## Code
```python
import random                                                                 #: Random starting points.
import pyomo.environ as pyo                                                   #: Import Pyomo.
                                                                              
def haverly():                                                                #: Model factory.
    m = pyo.ConcreteModel()                                                   
    m.A = pyo.Var(bounds=(0, 300)); m.B = pyo.Var(bounds=(0, 300))            #: Crude flows into the pool.
    m.px = pyo.Var(bounds=(0, 100)); m.py = pyo.Var(bounds=(0, 200))          #: Pool → products.
    m.cx = pyo.Var(bounds=(0, 100)); m.cy = pyo.Var(bounds=(0, 200))          #: Crude C → products.
    m.q = pyo.Var(bounds=(1, 3))                                              #: Pool sulfur %. Bounds come from the crude qualities.
    m.profit = pyo.Objective(sense=pyo.maximize, expr=                        
        9 * (m.px + m.cx) + 15 * (m.py + m.cy) - 6 * m.A - 16 * m.B - 10 * (m.cx + m.cy))
    m.mass = pyo.Constraint(expr=m.A + m.B == m.px + m.py)                    #: Linear mass balance.
    m.sulfur = pyo.Constraint(expr=3 * m.A + 1 * m.B == m.q * (m.px + m.py))  #: Bilinear q·flow.
    m.specX = pyo.Constraint(expr=m.q * m.px + 2 * m.cx <= 2.5 * (m.px + m.cx))  #: Bilinear quality spec for X.
    m.specY = pyo.Constraint(expr=m.q * m.py + 2 * m.cy <= 1.5 * (m.py + m.cy))  #: Bilinear quality spec for Y.
    m.demX = pyo.Constraint(expr=m.px + m.cx <= 100)                          
    m.demY = pyo.Constraint(expr=m.py + m.cy <= 200)                          
    return m                                                                  
                                                                              
random.seed(1)                                                                #: Reproducible starts.
ipopt = pyo.SolverFactory("ipopt")                                            
found = {}                                                                    #: Count how often each local optimum appears.
for trial in range(20):                                                       #: 20 random starts.
    m = haverly()                                                             
    for v in m.component_data_objects(pyo.Var):                               #: **component_data_objects** iterates over every scalar variable in the model.
        v.set_value(random.uniform(v.lb, v.ub))                               #: Random start inside the bounds.
    ipopt.solve(m)                                                            
    val = round(pyo.value(m.profit))                                          
    found[val] = found.get(val, 0) + 1                                        
print("Ipopt local optima found (profit: times):", dict(sorted(found.items())))
                                                                              
g = haverly()                                                                 #: Fresh model for the global solver.
res = pyo.SolverFactory("couenne").solve(g)                                   #: **Couenne**: spatial branch-and-bound, proves global optimality for nonconvex MINLP/NLP.
print(f"Couenne global optimum: profit = {pyo.value(g.profit):.1f} ({res.solver.termination_condition})")
print(f"  A={pyo.value(g.A):.0f}, B={pyo.value(g.B):.0f}, pool q={pyo.value(g.q):.2f}%, "
      f"py={pyo.value(g.py):.0f}, cy={pyo.value(g.cy):.0f}, px={pyo.value(g.px):.0f}, cx={pyo.value(g.cx):.0f}")
```

## Understanding the result
The proven global optimum is a profit of **400**: the pool holds only crude B (q = 1%), which is blended 50/50 with crude C into product Y (sulfur exactly 1.5%). In our 20 random starts Ipopt reached 400 nineteen times but **got stuck at 100 once**. A local solver gives no warning when that happens; on larger pooling networks the bad runs become the majority. Bilinear terms (quality × flow, price × quantity, concentration × volume) appear everywhere in chemical, energy and supply-chain research. Always ask: **is my model convex?** If not, multi-start local search gives no guarantee, so use a global solver (Couenne, BARON, SCIP, Gurobi's nonconvex mode) or convex relaxations (McCormick envelopes).

## Try it yourself
- Replace the bilinear terms with McCormick envelopes to get an LP **upper bound** on profit.
- Raise product X's price to $10 and re-run both approaches.

@@@ h10
title: Benders Decomposition for Facility Location
concepts: master/subproblem loop, ConstraintList cuts, duals from Suffix, mutable Params for fixed decisions, convergence bounds
summary: Implement a research-grade decomposition algorithm: split a MILP into a master and an LP subproblem and add cuts until optimal.
@@@
## Problem
Solve a capacitated facility-location problem (8 sites, 40 customers, random data) with **Benders decomposition**:

- The **master problem** chooses which sites to open (binaries y) plus an estimate θ of transport cost.
- The **subproblem**, for fixed ŷ, is an LP that routes demand at minimum cost. Its **dual values** give a cut θ ≥ Q(ŷ) + Σ_j gⱼ(yⱼ − ŷⱼ).

Iterate until lower and upper bounds meet, and check against solving the full MILP directly.

## Mathematical model
```model
Master:     min  Σ_j f_j y_j + θ     s.t.  Benders cuts,  Σ_j cap_j y_j ≥ Σ_i d_i,  y ∈ {0,1}
Sub(ŷ):     Q(ŷ) = min Σ c_ij x_ij + P·Σ u_i
                   s.t.  Σ_j x_ij + u_i = d_i           (u = unmet demand, keeps it feasible)
                         Σ_i x_ij ≤ cap_j·ŷ_j            (dual π_j)
                         x_ij ≤ d_i·ŷ_j                  (dual μ_ij)
Cut slope:  g_j = ∂Q/∂y_j = π_j·cap_j + Σ_i μ_ij·d_i
Bounds:     LB = master objective,   UB = min over iterations of Σ f_j ŷ_j + Q(ŷ)
```

## Code
```python
import time                                                                       #: Timing.
import numpy as np                                                                #: Data.
import pyomo.environ as pyo                                                       #: Import Pyomo.
                                                                                  
rng = np.random.default_rng(42)                                                   #: Random instance.
nI, nJ = 40, 8                                                                    #: Customers, sites.
d = rng.integers(10, 40, nI).astype(float)                                        #: Demands.
cap = rng.integers(150, 300, nJ).astype(float)                                    #: Capacities.
f = rng.integers(1500, 3000, nJ).astype(float)                                    #: Fixed costs.
cxy, sxy = rng.uniform(0, 100, (nI, 2)), rng.uniform(0, 100, (nJ, 2))             #: Coordinates.
c = np.linalg.norm(cxy[:, None] - sxy[None], axis=2)                              #: Unit transport cost = distance.
P = 1000.0                                                                        #: Penalty for unmet demand (large).
I, J = range(nI), range(nJ)                                                       
                                                                                  
sub = pyo.ConcreteModel()                                                         #: ---- Subproblem (built once, re-solved many times) ----
sub.ybar = pyo.Param(J, mutable=True, initialize=1.0)                             #: Fixed master decision, updated each iteration.
sub.x = pyo.Var(I, J, within=pyo.NonNegativeReals)                                
sub.u = pyo.Var(I, within=pyo.NonNegativeReals)                                   
sub.obj = pyo.Objective(expr=sum(c[i, j] * sub.x[i, j] for i in I for j in J) + P * sum(sub.u[i] for i in I))
sub.dem = pyo.Constraint(I, rule=lambda s, i: sum(s.x[i, j] for j in J) + s.u[i] == d[i])
sub.capc = pyo.Constraint(J, rule=lambda s, j: sum(s.x[i, j] for i in I) <= cap[j] * s.ybar[j])  #: RHS depends on ŷ.
sub.link = pyo.Constraint(I, J, rule=lambda s, i, j: s.x[i, j] <= d[i] * s.ybar[j])  #: RHS depends on ŷ.
sub.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)                                #: Import duals = ∂(objective)/∂(right-hand side).
                                                                                  
mas = pyo.ConcreteModel()                                                         #: ---- Master problem ----
mas.y = pyo.Var(J, within=pyo.Binary)                                             
mas.theta = pyo.Var(within=pyo.NonNegativeReals)                                  #: Estimate of the subproblem cost.
mas.obj = pyo.Objective(expr=sum(f[j] * mas.y[j] for j in J) + mas.theta)         
mas.enough = pyo.Constraint(expr=sum(cap[j] * mas.y[j] for j in J) >= d.sum())    #: Valid inequality: open enough capacity.
mas.cuts = pyo.ConstraintList()                                                   #: Benders cuts are appended here, one per iteration.
                                                                                  
solver = pyo.SolverFactory("highs")                                               
LB, UB, t0 = -np.inf, np.inf, time.time()                                         
print(" it        LB          UB      gap")                                       
for it in range(1, 51):                                                           #: At most 50 iterations.
    solver.solve(mas)                                                             #: 1) Solve master → lower bound and trial ŷ.
    LB = pyo.value(mas.obj)                                                       
    yhat = {j: round(pyo.value(mas.y[j])) for j in J}                             
    for j in J:                                                                   
        sub.ybar[j] = yhat[j]                                                     #: 2) Pass ŷ to the subproblem.
    solver.solve(sub)                                                             #: 3) Solve the LP subproblem.
    Q = pyo.value(sub.obj)                                                        
    UB = min(UB, sum(f[j] * yhat[j] for j in J) + Q)                              #: Any ŷ gives a feasible solution → upper bound.
    gap = (UB - LB) / UB                                                          
    print(f"{it:3d} {LB:11.1f} {UB:11.1f} {gap:8.4%}")                            
    if gap < 1e-6:                                                                #: Converged: bounds meet.
        break                                                                     
    g = {j: sub.dual[sub.capc[j]] * cap[j] + sum(sub.dual[sub.link[i, j]] * d[i] for i in I) for j in J}  #: Cut slope from the duals (chain rule on RHS = cap·y and d·y).
    mas.cuts.add(mas.theta >= Q + sum(g[j] * (mas.y[j] - yhat[j]) for j in J))   #: 4) Add the optimality cut and repeat.
t_benders = time.time() - t0                                                      
                                                                                  
full = pyo.ConcreteModel()                                                        #: ---- Check: monolithic MILP ----
full.y = pyo.Var(J, within=pyo.Binary); full.x = pyo.Var(I, J, within=pyo.NonNegativeReals)
full.obj = pyo.Objective(expr=sum(f[j] * full.y[j] for j in J) + sum(c[i, j] * full.x[i, j] for i in I for j in J))
full.dem = pyo.Constraint(I, rule=lambda m, i: sum(m.x[i, j] for j in J) == d[i])
full.capc = pyo.Constraint(J, rule=lambda m, j: sum(m.x[i, j] for i in I) <= cap[j] * m.y[j])
full.link = pyo.Constraint(I, J, rule=lambda m, i, j: m.x[i, j] <= d[i] * m.y[j])
solver.solve(full)                                                                
print(f"Benders: {UB:.1f} in {it} iterations ({t_benders:.1f}s); open sites {[j for j in J if yhat[j]]}")
print(f"Full MILP: {pyo.value(full.obj):.1f}; open sites {[j for j in J if pyo.value(full.y[j]) > 0.5]}")
```

## Understanding the result
The lower bound rises and the upper bound falls until they meet at the same optimum as the full MILP. On this small instance the full MILP is faster. Benders pays off when the subproblem decomposes (e.g., one LP per scenario in stochastic programs, solved in parallel) or is huge. The ingredients are the core of many research algorithms: **mutable Params** to pass fixed decisions, **Suffix duals** for sensitivities, and a **ConstraintList** that grows inside a Python loop.

## Try it yourself
- Add the cuts from the **LP relaxation** of the master first (warm-up phase) to speed up convergence.
- Make it a two-stage stochastic problem: one subproblem per demand scenario, and add a cut per scenario (multi-cut Benders).
