"""
The Pyomo Companion, Example R09 (Research)
Day-Ahead Smart-Grid Dispatch with PV, Wind, Battery and V2G Electric Vehicles (Sensors 2021)

Minimize grid imports for a microgrid by scheduling a battery and vehicle-to-grid EVs
around renewable output.

Based on:
  Day Ahead Optimal Dispatch Schedule in a Smart Grid Containing Distributed Energy
  Resources and Electric Vehicles. Sensors, 21(21), 7295 (2021).
  https://www.mdpi.com/1424-8220/21/21/7295
  This is a simplified re-implementation for teaching, using synthetic data.

PROBLEM

A microgrid over 24 hours has PV and wind generation, a building load, a 200 kWh / 50 kW battery, and three EVs (60 kWh, 11 kW chargers) parked during known windows. Each EV must leave with at least 80% charge. Surplus renewable power can be curtailed; grid export earns nothing. Minimize total grid import, comparing V2G enabled (EVs may discharge) with smart charging only.

MODEL

    minimize   Σ_t import_t
    s.t.       PV_t + WT_t + import_t + bdis_t + Σ_e edis_{e,t} = load_t + bch_t + Σ_e ech_{e,t} + curtail_t
               battery:  bsoc_t = bsoc_{t−1} + 0.95·bch_t − bdis_t/0.95,   bch_t ≤ 50·ub_t,  bdis_t ≤ 50·(1 − ub_t)
               EV e:     esoc_{e,t} = esoc_{e,t−1} + 0.92·ech − edis/0.92,  ech, edis = 0 when not parked,
                         ech ≤ 11·ue,  edis ≤ 11·(1 − ue),  esoc_{e,departure} ≥ 0.8·60

Concepts: microgrid energy balance, EV availability windows, mode-exclusivity binaries, Bonmin (as in the paper), scenario comparison
Solvers:  bonmin

Author: Mahir Absar Khan
"""
# Profiles.
import numpy as np
# Dispatch plot.
import matplotlib.pyplot as plt
# Pyomo.
import pyomo.environ as pyo

T = range(24); h = np.arange(24)
# PV output (kW): daylight bell curve.
pv = np.clip(120 * np.sin((h - 6) / 13 * np.pi), 0, None)
# Wind output (kW): stronger at night.
wt = 30 + 20 * np.cos(h / 24 * 2 * np.pi)
# Building load with morning and evening peaks.
load = 70 + 40 * np.exp(-((h - 19) ** 2) / 6) + 25 * np.exp(-((h - 8) ** 2) / 4)
# Workplace EVs: arrival/departure hour, kWh on arrival.
EVS = {"EV1": dict(arr=8, dep=17, soc0=20), "EV2": dict(arr=9, dep=18, soc0=30),
       # An evening visitor.
       "EV3": dict(arr=18, dep=23, soc0=25)}

def dispatch(v2g=True):
    m = pyo.ConcreteModel()
    m.T = pyo.Set(initialize=T, ordered=True); m.E = pyo.Set(initialize=EVS.keys())
    # Grid import.
    m.imp = pyo.Var(m.T, within=pyo.NonNegativeReals)
    # Curtailed renewable power.
    m.cur = pyo.Var(m.T, within=pyo.NonNegativeReals)
    # Battery power.
    m.bch = pyo.Var(m.T, bounds=(0, 50)); m.bdis = pyo.Var(m.T, bounds=(0, 50))
    m.bsoc = pyo.Var(m.T, bounds=(20, 200)); m.ub = pyo.Var(m.T, within=pyo.Binary) #: Battery energy and charge/discharge mode.
    m.ech = pyo.Var(m.E, m.T, bounds=(0, 11)); m.edis = pyo.Var(m.E, m.T, bounds=(0, 11))
    m.esoc = pyo.Var(m.E, m.T, bounds=(0, 60)); m.ue = pyo.Var(m.E, m.T, within=pyo.Binary)
    # EVs can only exchange power while parked.
    for e, d in EVS.items():
        for t in T:
            if not (d["arr"] <= t < d["dep"]):
                m.ech[e, t].fix(0); m.edis[e, t].fix(0)
            if not v2g:
                # Smart-charging scenario: no discharging.
                m.edis[e, t].fix(0)
    # Minimize imported energy.
    m.obj = pyo.Objective(expr=sum(m.imp[t] for t in m.T))
    # Power balance at the microgrid bus.
    m.balance = pyo.Constraint(m.T, rule=lambda m, t:
        float(pv[t] + wt[t]) + m.imp[t] + m.bdis[t] + sum(m.edis[e, t] for e in m.E)
        == float(load[t]) + m.bch[t] + sum(m.ech[e, t] for e in m.E) + m.cur[t])
    # Can curtail at most what is produced.
    m.cur_lim = pyo.Constraint(m.T, rule=lambda m, t: m.cur[t] <= float(pv[t] + wt[t]))
    m.bsoc_bal = pyo.Constraint(m.T, rule=lambda m, t:
        m.bsoc[t] == (100 if t == 0 else m.bsoc[t - 1]) + 0.95 * m.bch[t] - m.bdis[t] / 0.95)
    # Leave the battery as full as we found it.
    m.bend = pyo.Constraint(expr=m.bsoc[23] >= 100)
    # Binary prevents simultaneous charge...
    m.bmode1 = pyo.Constraint(m.T, rule=lambda m, t: m.bch[t] <= 50 * m.ub[t])
    # ...and discharge.
    m.bmode2 = pyo.Constraint(m.T, rule=lambda m, t: m.bdis[t] <= 50 * (1 - m.ub[t]))
    m.esoc_bal = pyo.Constraint(m.E, m.T, rule=lambda m, e, t:
        m.esoc[e, t] == (EVS[e]["soc0"] if t == 0 else m.esoc[e, t - 1]) + 0.92 * m.ech[e, t] - m.edis[e, t] / 0.92)
    m.emode1 = pyo.Constraint(m.E, m.T, rule=lambda m, e, t: m.ech[e, t] <= 11 * m.ue[e, t])
    m.emode2 = pyo.Constraint(m.E, m.T, rule=lambda m, e, t: m.edis[e, t] <= 11 * (1 - m.ue[e, t]))
    # Owner's requirement at departure.
    m.depart = pyo.Constraint(m.E, rule=lambda m, e: m.esoc[e, EVS[e]["dep"] - 1] >= 0.8 * 60)
    # Bonmin, as in the paper (handles MILP and convex MINLP).
    res = pyo.SolverFactory("bonmin").solve(m)
    return m, res

out = {}
for label, flag in [("smart charging", False), ("V2G", True)]:
    mdl, res = dispatch(flag)
    out[label] = mdl
    imp = pyo.value(mdl.obj); cur = sum(pyo.value(mdl.cur[t]) for t in T)
    evd = sum(pyo.value(mdl.edis[e, t]) for e in EVS for t in T)
    print(f"{label:15s} status={res.solver.termination_condition}  grid import={imp:6.1f} kWh  curtailed={cur:5.1f} kWh  EV→grid={evd:5.1f} kWh")
print(f"Renewables {pv.sum() + wt.sum():.0f} kWh vs load {load.sum():.0f} kWh + EV needs")

# Plot the V2G dispatch.
mv = out["V2G"]
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(h, load, "k--", lw=1, label="load"); ax.fill_between(h, 0, pv + wt, color="#9bb7c4", alpha=0.6, label="PV + wind")
ax.bar(h, [pyo.value(mv.imp[t]) for t in T], color="#ff2e7e", label="grid import")
ax.plot(h, [sum(pyo.value(mv.ech[e, t]) - pyo.value(mv.edis[e, t]) for e in EVS) for t in T], color="#06222e", lw=2, label="EV net charging")
ax.set_xlabel("hour"); ax.set_ylabel("kW"); ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig("r09_microgrid.png", dpi=110)
