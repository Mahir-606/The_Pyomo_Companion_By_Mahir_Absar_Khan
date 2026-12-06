"""
The Pyomo Companion, Example M02 (Medium)
Markowitz Portfolio and the Efficient Frontier

Minimize portfolio risk for a target return, then sweep the target to trace the
efficient frontier.

PROBLEM

An investor splits money across five assets. Expected annual returns and the covariance matrix are estimated from data (illustrative numbers below). For a required expected return *R*, find the weights with the lowest variance: no short-selling, weights sum to 1. Then repeat for many values of *R* to draw the efficient frontier.

MODEL

    minimize     Σ_i Σ_j w[i]·Σ[i,j]·w[j]          (portfolio variance)
    subject to   Σ_i μ[i]·w[i] ≥ R                  (target return, R is a mutable Param)
                 Σ_i w[i] = 1,   w[i] ≥ 0

Concepts: quadratic objective, mutable Param in a loop, re-solving, Ipopt, plotting a frontier
Solvers:  ipopt

Author: Mahir Absar Khan
"""
# NumPy for the data.
import numpy as np
# For the frontier plot.
import matplotlib.pyplot as plt
# Import Pyomo.
import pyomo.environ as pyo

# Asset names.
assets = ["Bonds", "BlueChip", "Tech", "EmergMkt", "Gold"]
# Expected annual returns.
mu = np.array([0.04, 0.08, 0.13, 0.11, 0.05])
# Annual volatilities (std. dev.).
vol = np.array([0.05, 0.15, 0.28, 0.24, 0.16])
# Correlation matrix between assets.
corr = np.array([[1.0, 0.2, 0.1, 0.1, 0.3],
                 [0.2, 1.0, 0.6, 0.5, 0.0],
                 [0.1, 0.6, 1.0, 0.5, -0.1],
                 [0.1, 0.5, 0.5, 1.0, 0.1],
                 [0.3, 0.0, -0.1, 0.1, 1.0]])
# Covariance Σ[i,j] = σ_i σ_j ρ_ij.
cov = np.outer(vol, vol) * corr
n = len(assets)

# New model.
m = pyo.ConcreteModel()
# Asset indices 0..4.
m.A = pyo.RangeSet(0, n - 1)
# Weights in [0, 1], starting from an equal split.
m.w = pyo.Var(m.A, bounds=(0, 1), initialize=1 / n)
# Target return as a mutable scalar Param, changed inside the loop below.
m.R = pyo.Param(initialize=0.08, mutable=True)
# Quadratic variance wᵀΣw.
m.risk = pyo.Objective(expr=sum(m.w[i] * cov[i, j] * m.w[j] for i in m.A for j in m.A))
# Fully invested.
m.budget = pyo.Constraint(expr=sum(m.w[i] for i in m.A) == 1)
# Expected return at least R. Uses the mutable Param.
m.target = pyo.Constraint(expr=sum(mu[i] * m.w[i] for i in m.A) >= m.R)

# Ipopt solves this convex QP reliably.
solver = pyo.SolverFactory("ipopt")
# Solve for R = 8%.
solver.solve(m)
print("Minimum-risk portfolio for an 8% target:")
for i in m.A:
    # Weights as percentages.
    print(f"  {assets[i]:9s} {pyo.value(m.w[i]):6.1%}")
# √variance = volatility.
print(f"  volatility = {pyo.value(m.risk) ** 0.5:.2%}")

# Collect (risk, return) points.
frontier = []
# Sweep 18 target returns.
for R in np.linspace(0.045, 0.13, 18):
    # Assigning to a mutable Param updates the constraint instantly.
    m.R = float(R)
    # Re-solve the same model.
    res = solver.solve(m)
    # Compare against the enum to keep only solved points.
    if res.solver.termination_condition == pyo.TerminationCondition.optimal:
        frontier.append((pyo.value(m.risk) ** 0.5, R))

print(f"Frontier points computed: {len(frontier)}")
# Plot the efficient frontier.
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(*zip(*frontier), "-o", color="#ff2e7e", ms=4, label="efficient frontier")
ax.scatter(vol, mu, color="#06222e", zorder=3, label="single assets")
for i, a in enumerate(assets):
    ax.annotate(a, (vol[i], mu[i]), xytext=(5, -3), textcoords="offset points", fontsize=8)
ax.set_xlabel("volatility (std. dev.)"); ax.set_ylabel("expected return"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("m02_frontier.png", dpi=110)
