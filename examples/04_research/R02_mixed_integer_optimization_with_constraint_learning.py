"""
The Pyomo Companion, Example R02 (Research)
Mixed-Integer Optimization with Constraint Learning (OptiCL, Operations Research 2025)

Plan a food basket where "palatability" is not a formula but a model learned from survey
data, with a trust region to avoid extrapolation.

Based on:
  Maragno, D., Wiberg, H., Bertsimas, D., Birbil, Ş. İ., den Hertog, D., & Fajemisin, A.
  O. (2025). Mixed-Integer Optimization with Constraint Learning. Operations Research,
  73(2), 1011–1028.
  https://arxiv.org/abs/2111.04469
  This is a simplified re-implementation for teaching, using synthetic data.

PROBLEM

A humanitarian agency designs a daily ration (grams per person) from eight commodities. It must meet 2,100 kcal, 52.5 g protein and 40 g fat at minimum cost. Nutrition is a formula, but acceptability is not: the agency has 500 historical rations that recipients rated acceptable or not. (The data here is synthetic: a hidden "true" acceptance model generates the labels, which lets us check the answers.) Learn acceptability with logistic regression, require a predicted acceptance probability ≥ 0.7, and compare three plans: cost-only, with the learned constraint, and with the learned constraint plus trust region.

MODEL

    minimize   Σ_f cost[f]·g[f]/1000
    s.t.       nutrition:  Σ_f n[f,k]·g[f]/100 ≥ req[k]                      ∀ k
               learned:    β₀ + Σ_f β_f·g[f]/100 ≥ log(0.7/0.3)               (logit of P(accept) ≥ 0.7)
               trust:      g = Σ_i λ_i·G_i,   Σ_i λ_i = 1,   λ ≥ 0             (inside the convex hull of observed rations)

Concepts: learned constraints from logistic regression, trust region via convex hull, prescriptive analytics evaluation
Solvers:  highs

Author: Mahir Absar Khan
"""
# Data generation.
import numpy as np
# Result table.
import pandas as pd
# The learned constraint model.
from sklearn.linear_model import LogisticRegression
# Import Pyomo.
import pyomo.environ as pyo

# Commodities.
foods = ["maize", "rice", "sorghum", "beans", "lentils", "oil", "sugar", "milk"]
# $ per kg (illustrative).
cost = np.array([0.35, 0.60, 0.30, 0.80, 0.90, 1.60, 0.70, 3.00])
# kcal per 100 g.
nutr = np.array([[350, 360, 335, 335, 340, 885, 400, 360],
                 # protein g per 100 g.
                 [9, 7, 11, 20, 24, 0, 0, 36],
                 # fat g per 100 g.
                 [4, 0.5, 3, 1.5, 1, 100, 0, 1]])
# Daily requirements.
req = np.array([2100, 52.5, 40])
# Typical ration (g) recipients are used to.
pref = np.array([250, 100, 50, 60, 40, 30, 20, 10])

# Synthetic survey.
rng = np.random.default_rng(1)
# 500 historical rations scattered around the typical one.
G = pref * rng.lognormal(0, 0.35, (500, 8))
# Hidden taste weights (unknown to the planner): sorghum is disliked.
taste = np.array([1.0, 1.5, -2.5, 0.5, 0.3, 2.0, 1.0, 0.5])
# Hidden truth, used ONLY to simulate survey data and to grade plans.
def true_logit(g):
    # Linear tastes plus a sharp drop for rations far from habits.
    return 1.0 + (taste * (g - pref) / 100).sum(-1) - 0.0001 * (((g - pref) / np.sqrt(pref / 50)) ** 2).sum(-1)
# Survey labels (accepted or not).
accepted = rng.uniform(size=500) < 1 / (1 + np.exp(-true_logit(G)))
# Learn P(accept | ration) from data (features in units of 100 g).
clf = LogisticRegression(max_iter=5000).fit(G / 100, accepted)
# Learned coefficients become constraint coefficients.
beta0, beta = float(clf.intercept_[0]), clf.coef_[0]
print(f"Survey: {accepted.mean():.0%} accepted; logistic model training accuracy {clf.score(G / 100, accepted):.0%}")

# Build and solve one of the three planning models.
def plan(learned=False, trust=False):
    m = pyo.ConcreteModel()
    m.F = pyo.RangeSet(0, 7)
    # Grams of each commodity.
    m.g = pyo.Var(m.F, bounds=(0, 600))
    # Daily cost in $.
    m.cost = pyo.Objective(expr=sum(float(cost[f]) * m.g[f] / 1000 for f in m.F))
    m.nutrition = pyo.Constraint(range(3), rule=lambda m, k:
        sum(float(nutr[k, f]) * m.g[f] / 100 for f in m.F) >= float(req[k]))
    # Embed the trained classifier as a linear constraint on its logit.
    if learned:
        m.palatable = pyo.Constraint(expr=beta0 + sum(float(beta[f]) * m.g[f] / 100 for f in m.F) >= np.log(0.7 / 0.3))
    # Trust region: the ration must be a convex combination of observed rations.
    if trust:
        m.I = pyo.RangeSet(0, len(G) - 1)
        # Weights λ_i on the 500 observed rations.
        m.lam = pyo.Var(m.I, within=pyo.NonNegativeReals)
        m.convex = pyo.Constraint(expr=sum(m.lam[i] for i in m.I) == 1)
        m.hull = pyo.Constraint(m.F, rule=lambda m, f: m.g[f] == sum(float(G[i, f]) * m.lam[i] for i in m.I))
    pyo.SolverFactory("highs").solve(m)
    return np.array([pyo.value(m.g[f]) for f in m.F]), pyo.value(m.cost)

# Evaluate each plan with both the learned and the hidden "true" model.
rows = []
for name, kw in [("cost only", {}), ("+ learned", dict(learned=True)), ("+ learned + trust region", dict(learned=True, trust=True))]:
    g, c = plan(**kw)
    # What the ML model believes.
    p_model = clf.predict_proba(g[None] / 100)[0, 1]
    # What is actually true (only knowable in a simulation).
    t = true_logit(g)
    rows.append([name, round(c, 3), f"{p_model:.0%}", f"{1 / (1 + np.exp(-t)):.0%}"] + list(np.round(g).astype(int)))
print(pd.DataFrame(rows, columns=["plan", "$/day", "P(accept) model", "P(accept) true"] + foods).to_string(index=False))
