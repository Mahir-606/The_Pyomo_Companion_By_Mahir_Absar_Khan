"""
The Pyomo Companion, Example H03 (Hard)
Unit Commitment: Scheduling Power Plants Hour by Hour

Decide which generators run each hour and their output to meet demand at minimum cost.

PROBLEM

A small grid has three generators and must meet the 24-hour demand below, plus a 10% spinning reserve (online capacity ≥ 1.1 × demand). Generators have minimum and maximum output, a fuel cost per MWh, a start-up cost, a ramping limit (MW/h) and a minimum up-time. Coal starts the day on at 250 MW; the others start off.

| Unit | Pmin | Pmax | $/MWh | Start-up $ | Ramp MW/h | Min up (h) |
|---|---|---|---|---|---|---|
| Coal | 150 | 400 | 20 | 2,000 | 100 | 6 |
| Gas CC | 80 | 250 | 35 | 800 | 150 | 3 |
| Peaker | 20 | 150 | 70 | 100 | 150 | 1 |

MODEL

    u[g,t] ∈ {0,1} on,  v[g,t] ∈ {0,1} start-up,  p[g,t] ≥ 0 output
    
    minimize   Σ_g Σ_t ( cost[g]·p[g,t] + start[g]·v[g,t] )
    s.t.       Σ_g p[g,t] = D[t];      Σ_g Pmax[g]·u[g,t] ≥ 1.1·D[t]
               Pmin[g]·u[g,t] ≤ p[g,t] ≤ Pmax[g]·u[g,t]
               v[g,t] ≥ u[g,t] − u[g,t−1]                            (start-up detection)
               p[g,t] − p[g,t−1] ≤ R[g] + Pmax[g]·(1 − u[g,t−1])     (ramp up), similarly ramp down
               Σ_{τ = t−UT+1..t} v[g,τ] ≤ u[g,t]                       (minimum up-time)

Concepts: on/off and start-up binaries, minimum up-time, ramping, reserve, stacked plot
Solvers:  highs

Author: Mahir Absar Khan
"""
# Dispatch plot.
import matplotlib.pyplot as plt
# Import Pyomo.
import pyomo.environ as pyo

# Hourly demand (MW), hours 1..24.
D = [310, 290, 280, 285, 300, 360, 450, 540, 600, 630, 650, 660,
     655, 640, 620, 610, 630, 690, 700, 670, 600, 500, 420, 350]
# Generator data incl. initial state u0, p0.
G = {"Coal":   dict(pmin=150, pmax=400, c=20, su=2000, ramp=100, ut=6, u0=1, p0=250),
     "GasCC":  dict(pmin=80,  pmax=250, c=35, su=800,  ramp=150, ut=3, u0=0, p0=0),
     "Peaker": dict(pmin=20,  pmax=150, c=70, su=100,  ramp=150, ut=1, u0=0, p0=0)}

# New model.
m = pyo.ConcreteModel()
# Generators.
m.G = pyo.Set(initialize=G.keys())
# Hours.
m.T = pyo.RangeSet(1, 24)
# On/off status.
m.u = pyo.Var(m.G, m.T, within=pyo.Binary)
# Start-up indicator.
m.v = pyo.Var(m.G, m.T, within=pyo.Binary)
# Output (MW).
m.p = pyo.Var(m.G, m.T, within=pyo.NonNegativeReals)

# Status in the previous hour, using the initial condition at t = 1.
def prev_u(m, g, t):
    return G[g]["u0"] if t == 1 else m.u[g, t - 1]
# Output in the previous hour.
def prev_p(m, g, t):
    return G[g]["p0"] if t == 1 else m.p[g, t - 1]

# Fuel + start-up cost.
m.cost = pyo.Objective(expr=sum(G[g]["c"] * m.p[g, t] + G[g]["su"] * m.v[g, t] for g in m.G for t in m.T))
# Power balance.
m.demand = pyo.Constraint(m.T, rule=lambda m, t: sum(m.p[g, t] for g in m.G) == D[t - 1])
# Spinning reserve.
m.reserve = pyo.Constraint(m.T, rule=lambda m, t: sum(G[g]["pmax"] * m.u[g, t] for g in m.G) >= 1.1 * D[t - 1])
# If on, at least Pmin.
m.pmin = pyo.Constraint(m.G, m.T, rule=lambda m, g, t: m.p[g, t] >= G[g]["pmin"] * m.u[g, t])
# If off, zero; if on, at most Pmax.
m.pmax = pyo.Constraint(m.G, m.T, rule=lambda m, g, t: m.p[g, t] <= G[g]["pmax"] * m.u[g, t])
# Off → on forces v = 1.
m.startup = pyo.Constraint(m.G, m.T, rule=lambda m, g, t: m.v[g, t] >= m.u[g, t] - prev_u(m, g, t))
# Ramp-up limit (relaxed in the start-up hour by the big-M term).
m.ramp_up = pyo.Constraint(m.G, m.T, rule=lambda m, g, t:
    m.p[g, t] - prev_p(m, g, t) <= G[g]["ramp"] + G[g]["pmax"] * (1 - prev_u(m, g, t)))
# Ramp-down limit (relaxed when shutting down).
m.ramp_dn = pyo.Constraint(m.G, m.T, rule=lambda m, g, t:
    prev_p(m, g, t) - m.p[g, t] <= G[g]["ramp"] + G[g]["pmax"] * (1 - m.u[g, t]))

# Minimum up-time.
@m.Constraint(m.G, m.T)
def min_up(m, g, t):
    # Hours in the last UT hours (clipped at hour 1).
    window = [tau for tau in range(t - G[g]["ut"] + 1, t + 1) if tau >= 1]
    # Any start-up within the window forces the unit to still be on.
    return sum(m.v[g, tau] for tau in window) <= m.u[g, t]

# Solve.
pyo.SolverFactory("highs").solve(m)
print(f"Total cost: ${pyo.value(m.cost):,.0f}")
# On/off pattern as a compact string.
for g in m.G:
    pattern = "".join("█" if pyo.value(m.u[g, t]) > 0.5 else "·" for t in m.T)
    starts = sum(round(pyo.value(m.v[g, t])) for t in m.T)
    print(f"  {g:7s} {pattern}  starts={starts}")

# Stacked dispatch chart.
fig, ax = plt.subplots(figsize=(7, 3.6))
hours = list(m.T)
ax.stackplot(hours, *[[pyo.value(m.p[g, t]) for t in m.T] for g in m.G],
             labels=list(m.G), colors=["#06222e", "#9bb7c4", "#ff2e7e"])
ax.plot(hours, D, "k--", lw=1, label="demand")
ax.set_xlabel("hour"); ax.set_ylabel("MW"); ax.legend(loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig("h03_dispatch.png", dpi=110)
