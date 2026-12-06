"""
The Pyomo Companion, Example R07 (Research)
Stochastic Day-Ahead Bidding of a Wind Farm with Storage (Computers & Chemical Engineering 2022)

Bid wind energy into the day-ahead market under forecast uncertainty and evaluate how
scenario quality and count affect real profits.

Based on:
  Cramer, E., Paeleke, L., Mitsos, A., & Dahmen, M. (2022). Normalizing flow-based day-
  ahead wind power scenario generation for profitable and reliable delivery commitments
  by wind farm operators. Computers & Chemical Engineering, 166, 107923.
  https://arxiv.org/abs/2204.02242
  This is a simplified re-implementation for teaching, using synthetic data.

PROBLEM

Reproduce the analysis pipeline on synthetic data (hourly instead of 15-minute steps; a simple conditional noise model stands in for the normalizing flow). For one day with a known forecast and prices, compare bids built from: (a) the point forecast only, (b) 10 *historical* unconditional scenarios, and (c) 3, 10 and 50 *conditional* scenarios. Evaluate each bid on 40 held-out realizations and report the average profit and the gap to perfect foresight.

MODEL

    First stage:   0 ≤ Pᴰ_t ≤ 100                                    (bids, MW)
    Scenario s:    Δ⁻_{s,t} ≥ Pᴰ_t − (W_{s,t} − Pin_{s,t} + Pout_{s,t}),  Δ⁻ ≥ 0     (shortfall; surplus can be curtailed)
                   SOC_{s,t} = SOC_{s,t−1} + 0.91·Pin_{s,t} − Pout_{s,t}/0.91,   SOC_{s,24} = 12.5,  0 ≤ SOC ≤ 25,  0 ≤ Pin, Pout ≤ 12.5
    maximize   Σ_t λ_t·Pᴰ_t − 1.5·Σ_t |λ_t|·Σ_s π_s·Δ⁻_{s,t}

Concepts: two-stage stochastic LP, scenario generation quality, fixing first-stage bids, re-optimizing recourse, perfect-information profit gap
Solvers:  highs

Author: Mahir Absar Khan
"""
# Scenario generation and statistics.
import numpy as np
# Results table.
import pandas as pd
# Pyomo.
import pyomo.environ as pyo

# Seeded.
rng = np.random.default_rng(2019)
T = 24; hrs = np.arange(T)
# Day-ahead prices (EUR/MWh), with a dip at night...
price = 45 + 18 * np.sin((hrs - 7) / 24 * 2 * np.pi) + rng.normal(0, 4, T)
# ...and one negative hour (why the penalty uses |λ|).
price[3] = -6.0
# Forecast capacity factor for tomorrow.
forecast = np.clip(0.55 + 0.25 * np.sin(hrs / 24 * 2 * np.pi + 1.0), 0, 1)

# Stand-in for the conditional generative model: forecast + AR(1) error.
def conditional(n):
    e = np.zeros((n, T)); e[:, 0] = rng.normal(0, 0.12, n)
    for t in range(1, T):
        # Errors persist over hours, as real forecast errors do.
        e[:, t] = 0.85 * e[:, t - 1] + rng.normal(0, 0.12 * np.sqrt(1 - 0.85**2), n)
    # MW for a 100 MW farm.
    return 100 * np.clip(forecast + e, 0, 1)
# Unconditional scenarios: profiles from *other* days, ignoring tomorrow's forecast.
def historical(n):
    shift = rng.uniform(0, 2 * np.pi, (n, 1)); level = rng.uniform(0.2, 0.8, (n, 1))
    return 100 * np.clip(level + 0.25 * np.sin(hrs / 24 * 2 * np.pi + shift) + rng.normal(0, 0.08, (n, T)), 0, 1)

# Wind-producer problem; with `bids` given it only re-optimizes storage.
def wp(scenarios, bids=None):
    S = range(len(scenarios))
    m = pyo.ConcreteModel()
    # Day-ahead bids.
    m.P = pyo.Var(range(T), bounds=(0, 100))
    if bids is not None:
        for t in range(T):
            # Evaluation mode: first stage fixed.
            m.P[t].fix(float(bids[t]))
    m.pin = pyo.Var(S, range(T), bounds=(0, 12.5)); m.pout = pyo.Var(S, range(T), bounds=(0, 12.5))
    m.soc = pyo.Var(S, range(T), bounds=(0, 25)); m.short = pyo.Var(S, range(T), within=pyo.NonNegativeReals)
    # Storage balance (initial charge 12.5 MWh).
    m.socbal = pyo.Constraint(S, range(T), rule=lambda m, s, t:
        m.soc[s, t] == (12.5 if t == 0 else m.soc[s, t - 1]) + 0.91 * m.pin[s, t] - m.pout[s, t] / 0.91)
    # Return to the initial charge.
    m.socend = pyo.Constraint(S, rule=lambda m, s: m.soc[s, T - 1] == 12.5)
    # Shortfall ≥ bid − delivered power.
    m.imb = pyo.Constraint(S, range(T), rule=lambda m, s, t:
        m.short[s, t] >= m.P[t] - (float(scenarios[s][t]) - m.pin[s, t] + m.pout[s, t]))
    # Can only charge from wind.
    m.charge_ok = pyo.Constraint(S, range(T), rule=lambda m, s, t: m.pin[s, t] <= float(scenarios[s][t]))
    m.profit = pyo.Objective(sense=pyo.maximize, expr=sum(float(price[t]) * m.P[t] for t in range(T))
        - 1.5 * sum(abs(float(price[t])) * m.short[s, t] for s in S for t in range(T)) / len(S))
    pyo.SolverFactory("highs").solve(m)
    return np.array([pyo.value(m.P[t]) for t in range(T)]), pyo.value(m.profit)

# Held-out "real" outcomes for evaluation.
tests = conditional(40)
# Perfect-information profit (bid knowing the outcome).
perfect = np.mean([wp([w])[1] for w in tests])
methods = {"point forecast": [100 * forecast], "historical (10)": historical(10),
           "conditional (3)": conditional(3), "conditional (10)": conditional(10), "conditional (50)": conditional(50)}
rows = []
for name, scen in methods.items():
    # 1) Stochastic bidding with this scenario set.
    bids, _ = wp(list(scen))
    # 2) Fix bids, re-optimize storage on each real outcome.
    actual = np.mean([wp([w], bids=bids)[1] for w in tests])
    rows.append([name, round(bids.sum()), round(actual), f"{(actual - perfect) / perfect:+.1%}"])
print(f"Perfect-information profit (avg): {perfect:,.0f} EUR")
print(pd.DataFrame(rows, columns=["scenarios", "total bid MWh", "avg profit EUR", "gap to perfect"]).to_string(index=False))
