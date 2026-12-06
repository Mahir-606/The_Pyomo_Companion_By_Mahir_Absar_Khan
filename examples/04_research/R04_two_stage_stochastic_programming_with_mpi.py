"""
The Pyomo Companion, Example R04 (Research)
Two-Stage Stochastic Programming with mpi-sppy (Math. Programming Computation 2023)

The farmer's planting problem under yield uncertainty, solved with mpi-sppy's real API,
plus the standard value-of-information analysis.

Based on:
  Knueven, B., Mildebrath, D., Muir, C., Siirola, J. D., Watson, J.-P., & Woodruff, D.
  L. (2023). A parallel hub-and-spoke system for large-scale scenario-based optimization
  under uncertainty. Mathematical Programming Computation, 15, 591–619.
  https://github.com/Pyomo/mpi-sppy
  This is a simplified re-implementation for teaching, using synthetic data.

PROBLEM

The classic farmer problem (Birge & Louveaux), which ships as an mpi-sppy example. A farmer has 500 acres for wheat, corn and sugar beets and must plant before knowing the weather. Yields are 20% below average, average, or 20% above, each with probability 1/3. After harvest the farmer must feed cattle (200 t wheat, 240 t corn), buying any shortfall at a premium, and can sell surplus. Beets sell at $36/t up to a 6,000 t quota and only $10/t beyond. Find the planting plan that minimizes expected cost, and report EVPI and VSS.

| | Wheat | Corn | Beets |
|---|---|---|---|
| Average yield (t/acre) | 2.5 | 3 | 20 |
| Planting cost ($/acre) | 150 | 230 | 260 |
| Selling price ($/t) | 170 | 150 | 36 (≤ 6,000 t), 10 above |
| Purchase price ($/t) | 238 | 210 | – |
| Cattle requirement (t) | 200 | 240 | – |

MODEL

    First stage:  acres[c] ≥ 0,  Σ_c acres[c] ≤ 500
    Scenario s:   yield_s[c]·acres[c] + buy_s[c] − sell_s[c] − sell_hi_s[c] ≥ req[c]
                  sell_s[beets] ≤ 6000
    minimize  Σ_c plant[c]·acres[c] + Σ_s π_s·( Σ_c buy_price[c]·buy_s[c] − sell_price[c]·sell_s[c] − 10·sell_hi_s[beets] )

Concepts: scenario_creator, attach_root_node, ExtensiveForm, EVPI and VSS analysis, fixing first-stage decisions
Solvers:  highs

Author: Mahir Absar Khan
"""
# Pyomo.
import pyomo.environ as pyo
# mpi-sppy utilities (scenario tree helpers).
import mpisppy.utils.sputils as sputils
# Builds and solves the extensive form.
from mpisppy.opt.ef import ExtensiveForm

# Crops.
CROPS = ["wheat", "corn", "beets"]
# Average yields.
YIELD = {"wheat": 2.5, "corn": 3.0, "beets": 20.0}
# Planting cost per acre.
PLANT = {"wheat": 150, "corn": 230, "beets": 260}
# Selling price (beets: within quota).
SELL = {"wheat": 170, "corn": 150, "beets": 36}
# Purchase price (beets cannot be bought).
BUY = {"wheat": 238, "corn": 210, "beets": 0}
# Cattle feed requirements.
REQ = {"wheat": 200, "corn": 240, "beets": 0}
# Scenario name → yield multiplier.
SCEN = {"below": 0.8, "average": 1.0, "above": 1.2}

# The mpi-sppy contract: name in, Pyomo model out.
def scenario_creator(scenario_name, prob=None):
    mult = SCEN[scenario_name]
    m = pyo.ConcreteModel(name=scenario_name)
    m.C = pyo.Set(initialize=CROPS)
    # First-stage decision (same in every scenario).
    m.acres = pyo.Var(m.C, within=pyo.NonNegativeReals)
    # Second-stage decisions...
    m.buy = pyo.Var(m.C, within=pyo.NonNegativeReals)
    m.sell = pyo.Var(m.C, within=pyo.NonNegativeReals)
    # ...sales above the beet quota.
    m.sell_hi = pyo.Var(m.C, within=pyo.NonNegativeReals)
    m.land = pyo.Constraint(expr=sum(m.acres[c] for c in m.C) <= 500)
    m.balance = pyo.Constraint(m.C, rule=lambda m, c:
        mult * YIELD[c] * m.acres[c] + m.buy[c] - m.sell[c] - m.sell_hi[c] >= REQ[c])
    m.quota = pyo.Constraint(expr=m.sell["beets"] <= 6000)
    m.no_buy_beets = pyo.Constraint(expr=m.buy["beets"] == 0)
    # Only beets have an above-quota market.
    m.no_hi = pyo.Constraint(expr=m.sell_hi["wheat"] + m.sell_hi["corn"] == 0)
    m.first_stage_cost = pyo.Expression(expr=sum(PLANT[c] * m.acres[c] for c in m.C))
    m.second_stage_cost = pyo.Expression(expr=sum(BUY[c] * m.buy[c] - SELL[c] * m.sell[c] for c in m.C) - 10 * m.sell_hi["beets"])
    # Each scenario model has the full (first + second stage) objective.
    m.obj = pyo.Objective(expr=m.first_stage_cost + m.second_stage_cost)
    # Tell mpi-sppy which variables are first-stage (non-anticipative).
    sputils.attach_root_node(m, m.first_stage_cost, [m.acres])
    # Scenario probability.
    m._mpisppy_probability = prob if prob is not None else 1 / len(SCEN)
    return m

# Build the extensive form from all scenarios.
ef = ExtensiveForm({"solver": "highs"}, list(SCEN), scenario_creator)
# One big LP with non-anticipativity linking the scenarios.
ef.solve_extensive_form()
# Recourse-problem value (expected cost).
RP = ef.get_objective_value()
# First-stage solution as {variable name: value}.
root = ef.get_root_solution()
# Pick out the acreage per crop by its Pyomo name.
acres = {c: root[f"acres[{c}]"] for c in CROPS}
print("Stochastic plan:", {c: round(a) for c, a in acres.items()}, f" expected profit = {-RP:,.0f}")

solver = pyo.SolverFactory("highs")
# Solve one scenario alone, optionally with planting fixed.
def solve_single(name, fixed=None, prob=1.0):
    m = scenario_creator(name, prob)
    if fixed:
        for c in CROPS:
            # Fix first-stage decisions → evaluate a given plan.
            m.acres[c].fix(fixed[c])
    solver.solve(m)
    return pyo.value(m.obj), {c: pyo.value(m.acres[c]) for c in CROPS}

# Wait-and-see: perfect foresight per scenario, averaged.
WS = sum(solve_single(s)[0] for s in SCEN) / len(SCEN)
# Expected-value plan: optimize for average yields.
_, ev_plan = solve_single("average")
# Evaluate the EV plan under uncertainty.
EEV = sum(solve_single(s, fixed=ev_plan)[0] for s in SCEN) / len(SCEN)
print("Mean-value plan:", {c: round(a) for c, a in ev_plan.items()})
print(f"WS = {-WS:,.0f}   RP = {-RP:,.0f}   EEV = {-EEV:,.0f}   (expected profits)")
# Minimization convention: EVPI = RP − WS, VSS = EEV − RP.
print(f"EVPI = RP − WS = {RP - WS:,.0f}    VSS = EEV − RP = {EEV - RP:,.0f}")
