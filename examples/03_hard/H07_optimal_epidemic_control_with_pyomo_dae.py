"""
The Pyomo Companion, Example H07 (Hard)
Optimal Epidemic Control with pyomo.dae

Choose a time-varying vaccination rate that minimizes infections plus intervention cost
in an SIR model.

PROBLEM

An SIR epidemic model (fractions of the population: Susceptible, Infected, Recovered) evolves as

dS/dt = −βSI − u(t)S,  dI/dt = βSI − γI,  dR/dt = γI + u(t)S

with β = 0.3/day, γ = 0.1/day, S(0) = 0.99, I(0) = 0.01 over 160 days. The control *u(t)* ∈ [0, 0.05] is the daily vaccination rate of susceptibles. Minimize ∫ (I(t) + 2·u(t)²) dt: infections plus a quadratic cost of intervention. Compare with no control.

MODEL

    minimize   J(T)     where   dJ/dt = I + 2u²,  J(0) = 0
    s.t.       the SIR ODEs above,   0 ≤ u(t) ≤ 0.05,   t ∈ [0, 160]
    Discretize with orthogonal collocation → a large sparse NLP → Ipopt.

Concepts: pyomo.dae, ContinuousSet, DerivativeVar, collocation discretization, integral cost via an extra state, Ipopt
Solvers:  ipopt

Author: Mahir Absar Khan
"""
# Plots.
import matplotlib.pyplot as plt
# Core Pyomo.
import pyomo.environ as pyo
# Differential-equation components.
from pyomo.dae import ContinuousSet, DerivativeVar

# Epidemic parameters and control limit.
BETA, GAMMA, T_END, UMAX = 0.3, 0.1, 160, 0.05

# Builds the controlled or uncontrolled model.
def build(control=True):
    m = pyo.ConcreteModel()
    # A continuous time domain from 0 to 160 days.
    m.t = ContinuousSet(bounds=(0, T_END))
    # State variables indexed by continuous time.
    m.S = pyo.Var(m.t, bounds=(0, 1))
    m.I = pyo.Var(m.t, bounds=(0, 1))
    m.R = pyo.Var(m.t, bounds=(0, 1))
    # Accumulated cost (integral) as an extra state.
    m.J = pyo.Var(m.t)
    # Control: vaccination rate between 0 and 0.05 per day.
    m.u = pyo.Var(m.t, bounds=(0, UMAX))
    # DerivativeVar: dS/dt, a variable linked to S by the discretization.
    m.dS = DerivativeVar(m.S, wrt=m.t)
    m.dI = DerivativeVar(m.I, wrt=m.t)
    m.dR = DerivativeVar(m.R, wrt=m.t)
    m.dJ = DerivativeVar(m.J, wrt=m.t)

    # ODEs written as constraints at every time point.
    m.ode_S = pyo.Constraint(m.t, rule=lambda m, t: m.dS[t] == -BETA * m.S[t] * m.I[t] - m.u[t] * m.S[t])
    m.ode_I = pyo.Constraint(m.t, rule=lambda m, t: m.dI[t] == BETA * m.S[t] * m.I[t] - GAMMA * m.I[t])
    m.ode_R = pyo.Constraint(m.t, rule=lambda m, t: m.dR[t] == GAMMA * m.I[t] + m.u[t] * m.S[t])
    # Running cost integrand.
    m.ode_J = pyo.Constraint(m.t, rule=lambda m, t: m.dJ[t] == m.I[t] + 2 * m.u[t] ** 2)

    # Initial conditions by fixing the states at t = 0.
    m.S[0].fix(0.99); m.I[0].fix(0.01); m.R[0].fix(0.0); m.J[0].fix(0.0)

    # Discretization transformation (Radau collocation).
    disc = pyo.TransformationFactory("dae.collocation")
    # 80 finite elements × 3 collocation points each.
    disc.apply_to(m, wrt=m.t, nfe=80, ncp=3, scheme="LAGRANGE-RADAU")
    if control:
        # Keep the control piecewise-constant per element (more realistic, better
        # conditioned).
        disc.reduce_collocation_points(m, var=m.u, ncp=1, contset=m.t)
    else:
        # Baseline: fixing u = 0 everywhere turns the optimizer into a simulator.
        m.u.fix(0)

    # Minimize the cost accumulated by the final time.
    m.obj = pyo.Objective(expr=m.J[T_END])
    # Initial guess for every state. Without it Ipopt starts from 0 and can fail.
    for t in m.t:
        # Rough epidemic shape.
        m.S[t] = 0.99 - 0.5 * t / T_END; m.I[t] = 0.05; m.R[t] = 0.5 * t / T_END
        # The cost grows roughly linearly. (Leaving J at 0 makes this solve fail!)
        m.J[t] = 0.05 * t
    return m

results = {}
for label, ctrl in [("no control", False), ("optimal control", True)]:
    mdl = build(ctrl)
    # One NLP with thousands of variables.
    res = pyo.SolverFactory("ipopt").solve(mdl)
    # Discretization points.
    tt = sorted(mdl.t)
    I = [pyo.value(mdl.I[t]) for t in tt]
    results[label] = (tt, I, [pyo.value(mdl.u[t]) for t in tt])
    peak = max(I)
    print(f"{label:15s} status={res.solver.termination_condition}  peak infected={peak:.1%} "
          f"on day {tt[I.index(peak)]:.0f}  cost J={pyo.value(mdl.obj):.2f}  final S={pyo.value(mdl.S[T_END]):.2f}")

# Infection curves and control profile.
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2))
for label, color in [("no control", "#888"), ("optimal control", "#ff2e7e")]:
    tt, I, u = results[label]
    a1.plot(tt, I, color=color, lw=2, label=label)
a1.set_title("Infected fraction I(t)"); a1.set_xlabel("day"); a1.legend(fontsize=8)
tt, _, u = results["optimal control"]
a2.step(tt, u, color="#06222e", where="post"); a2.set_title("Vaccination rate u(t)"); a2.set_xlabel("day")
fig.tight_layout(); fig.savefig("h07_sir.png", dpi=110)
