"""
The Pyomo Companion, Example H04 (Hard)
Two-Stage Stochastic Capacity Planning with Scenario Blocks

Choose capacity before demand is known; quantify the value of modeling uncertainty.

PROBLEM

A manufacturer must choose its production capacity K now (cost $25 per unit of capacity). Next season, demand *D* is uncertain and skewed: five equally likely scenarios of 150, 200, 250, 400 and 600 units (mean 320, median 250). Once demand is known, it produces in-house up to K ($30/unit), can outsource any amount ($80/unit), and sells at $100/unit. Unmet demand is lost.

Find the capacity that maximizes expected profit, and compute two research metrics: the Value of the Stochastic Solution (VSS) and the Expected Value of Perfect Information (EVPI).

MODEL

    First stage:   K ≥ 0
    Second stage (each scenario s):  y_s (in-house) ≤ K,   o_s (outsourced),   y_s + o_s ≤ D_s
    
    maximize   −25K + Σ_s π_s·( 100(y_s + o_s) − 30y_s − 80o_s )

Concepts: Block indexed by scenarios, first- vs second-stage variables, fix(), EV solution, VSS, EVPI
Solvers:  highs

Author: Mahir Absar Khan
"""
# Import Pyomo.
import pyomo.environ as pyo

# Demand per scenario (right-skewed).
scen = {"s1": 150, "s2": 200, "s3": 250, "s4": 400, "s5": 600}
# Equal probabilities.
prob = {s: 1 / len(scen) for s in scen}
# Capacity, in-house, outsource cost, and price.
CK, CY, CO, PRICE = 25, 30, 80, 100

# A Block rule: builds a sub-model `b` for scenario s.
def scenario_block(b, s):
    # `b.model()` returns the top-level model, to reach first-stage variable K.
    m = b.model()
    # In-house production in this scenario.
    b.y = pyo.Var(within=pyo.NonNegativeReals)
    # Outsourced units in this scenario.
    b.o = pyo.Var(within=pyo.NonNegativeReals)
    # Second stage is limited by the first-stage decision.
    b.cap = pyo.Constraint(expr=b.y <= m.K)
    # Cannot sell more than demand.
    b.dem = pyo.Constraint(expr=b.y + b.o <= m.D[s])
    # Scenario operating profit.
    b.profit = pyo.Expression(expr=PRICE * (b.y + b.o) - CY * b.y - CO * b.o)

# Builds the extensive form for any scenario data (reused below).
def build(demands, probs):
    m = pyo.ConcreteModel()
    # Scenario set.
    m.S = pyo.Set(initialize=demands.keys())
    # Demand per scenario.
    m.D = pyo.Param(m.S, initialize=demands)
    # Probability per scenario.
    m.pr = pyo.Param(m.S, initialize=probs)
    # First-stage variable: one value for all scenarios (non-anticipative).
    m.K = pyo.Var(within=pyo.NonNegativeReals)
    # One Block per scenario: `m.scen["s3"].y` etc.
    m.scen = pyo.Block(m.S, rule=scenario_block)
    # Expected profit = −capacity cost + Σ probability × scenario profit.
    m.obj = pyo.Objective(expr=-CK * m.K + sum(m.pr[s] * m.scen[s].profit for s in m.S), sense=pyo.maximize)
    return m

solver = pyo.SolverFactory("highs")

# 1) Stochastic program (recourse problem, RP).
sp = build(scen, prob); solver.solve(sp)
RP, K_sp = pyo.value(sp.obj), pyo.value(sp.K)
print(f"Stochastic solution: K = {K_sp:.0f}, expected profit = {RP:,.0f}")
for s in sp.S:
    b = sp.scen[s]
    print(f"  {s}: demand {scen[s]:3d}  in-house {pyo.value(b.y):4.0f}  outsourced {pyo.value(b.o):4.0f}")

# 2) Expected-value (EV) problem: plan for average demand.
mean_d = sum(prob[s] * scen[s] for s in scen)
# A single "scenario" with probability 1.
ev = build({"mean": mean_d}, {"mean": 1.0}); solver.solve(ev)
K_ev = pyo.value(ev.K)

# 3) EEV: evaluate the EV capacity against the real scenarios.
eev = build(scen, prob)
# fix() freezes a variable at a value; the solver treats it as a constant.
eev.K.fix(K_ev)
solver.solve(eev); EEV = pyo.value(eev.obj)

# 4) Wait-and-see (WS): perfect foresight for each scenario.
WS = 0
for s in scen:
    # Plan as if scenario s were certain.
    ws = build({s: scen[s]}, {s: 1.0}); solver.solve(ws)
    # Weight each perfect-foresight profit by its probability.
    WS += prob[s] * pyo.value(ws.obj)

print(f"EV plan: K = {K_ev:.0f} (plans for mean demand {mean_d:.0f})")
print(f"RP  (stochastic)        = {RP:9,.0f}")
print(f"EEV (mean-value plan)   = {EEV:9,.0f}")
print(f"WS  (perfect foresight) = {WS:9,.0f}")
# For maximization: VSS = RP − EEV ≥ 0.
print(f"VSS  = RP − EEV = {RP - EEV:,.0f}   ← value of modeling uncertainty")
# EVPI = WS − RP ≥ 0.
print(f"EVPI = WS − RP  = {WS - RP:,.0f}   ← most you should pay for a perfect forecast")
