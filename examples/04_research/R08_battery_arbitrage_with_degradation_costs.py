"""
The Pyomo Companion, Example R08 (Research)
Battery Arbitrage with Degradation Costs (Energy Storage 2024)

Schedule a battery against hourly prices, then measure how ignoring degradation inflates
apparent profits.

Based on:
  Schade, C., & Egging-Bratseth, R. (2024). Battery degradation: Impact on economic
  dispatch. Energy Storage, 6(2), e588.
  https://onlinelibrary.wiley.com/doi/full/10.1002/est2.588
  This is a simplified re-implementation for teaching, using synthetic data.

PROBLEM

A 1 MW / 2 MWh battery (charge and discharge efficiency 95%, usable state of charge 10–90%) trades a week of hourly day-ahead prices (synthetic, seeded). Degradation cost per MWh discharged = replacement cost (€/kWh) × 1000 / (cycle life 5,000 × depth 0.8). For replacement costs of 0–300 €/kWh:

1. Schedule with degradation in the objective.
2. Schedule ignoring degradation, then charge the degradation ex post.

Compare net profits and equivalent full cycles.

MODEL

    maximize   Σ_t λ_t·(dis_t − ch_t) − c_deg·Σ_t dis_t
    s.t.       soc_t = soc_{t−1} + 0.95·ch_t − dis_t / 0.95,    0.2 ≤ soc_t ≤ 1.8 MWh
               0 ≤ ch_t, dis_t ≤ 1 MW,    soc_end = soc_start = 1.0
    c_deg = R·1000 / (5000·0.8)   [€/MWh],   R = replacement cost in €/kWh

Concepts: storage scheduling LP, degradation cost per throughput, sensitivity sweep, ex-post evaluation of "hidden" costs
Solvers:  highs

Author: Mahir Absar Khan
"""
# Prices and arrays.
import numpy as np
# Results table.
import pandas as pd
# Sensitivity chart.
import matplotlib.pyplot as plt
# Pyomo.
import pyomo.environ as pyo

# One synthetic week of hourly prices.
rng = np.random.default_rng(24)
H = 24 * 7; hrs = np.arange(H)
# Two daily peaks.
daily = 60 + 25 * np.sin((hrs % 24 - 9) / 24 * 2 * np.pi) + 15 * np.sin((hrs % 24 - 15) / 12 * 2 * np.pi)
# Hourly noise plus day-to-day level shifts.
price = daily + rng.normal(0, 8, H) + np.repeat(rng.normal(0, 10, 7), 24)

# Build once, re-solve for every cost assumption.
m = pyo.ConcreteModel()
m.T = pyo.RangeSet(0, H - 1)
# Degradation cost in the objective (€/MWh discharged).
m.cdeg = pyo.Param(mutable=True, initialize=0.0)
# Charge / discharge power (MW = MWh per hour).
m.ch = pyo.Var(m.T, bounds=(0, 1)); m.dis = pyo.Var(m.T, bounds=(0, 1))
# State of charge within 10–90% of 2 MWh.
m.soc = pyo.Var(m.T, bounds=(0.2, 1.8))
m.bal = pyo.Constraint(m.T, rule=lambda m, t: m.soc[t] == (1.0 if t == 0 else m.soc[t - 1]) + 0.95 * m.ch[t] - m.dis[t] / 0.95)
# Finish where we started (no free energy).
m.end = pyo.Constraint(expr=m.soc[H - 1] == 1.0)
# Market revenue.
m.revenue = pyo.Expression(expr=sum(float(price[t]) * (m.dis[t] - m.ch[t]) for t in m.T))
# MWh discharged.
m.throughput = pyo.Expression(expr=sum(m.dis[t] for t in m.T))
m.obj = pyo.Objective(expr=m.revenue - m.cdeg * m.throughput, sense=pyo.maximize)
solver = pyo.SolverFactory("highs")

# Solve with a given degradation cost in the objective.
def run(cdeg_model):
    m.cdeg = cdeg_model; solver.solve(m)
    return pyo.value(m.revenue), pyo.value(m.throughput)

# Degradation-blind schedule (computed once).
rev0, thr0 = run(0.0)
rows = []
# Replacement cost sweep (€/kWh).
for R in [0, 50, 100, 150, 200, 300]:
    # €/MWh discharged.
    c = R * 1000 / (5000 * 0.8)
    # Degradation-aware schedule.
    rev, thr = run(c)
    # Equivalent full cycles = throughput / usable capacity (1.6 MWh).
    rows.append([R, round(c, 1), round(rev - c * thr), round(thr / 1.6, 1),
                 round(rev0), round(rev0 - c * thr0), round(thr0 / 1.6, 1)])
df = pd.DataFrame(rows, columns=["R €/kWh", "c_deg €/MWh", "aware: net €", "aware: cycles",
                                 "blind: apparent €", "blind: true net €", "blind: cycles"])
print(df.to_string(index=False))

# Value of modeling degradation.
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(df["R €/kWh"], df["aware: net €"], "-o", color="#ff2e7e", label="degradation-aware schedule")
ax.plot(df["R €/kWh"], df["blind: true net €"], "-o", color="#06222e", label="blind schedule, true net")
ax.axhline(0, color="#999", lw=0.8); ax.set_xlabel("battery replacement cost (€/kWh)"); ax.set_ylabel("weekly net profit (€)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("r08_degradation.png", dpi=110)
