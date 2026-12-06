"""
The Pyomo Companion, Example R05 (Research)
Parameter Estimation with Uncertainty using parmest (Pyomo contrib)

Estimate kinetic parameters from experimental data and quantify their uncertainty by
bootstrap, using Pyomo's parmest exactly as in the paper.

Based on:
  Klise, K. A., Nicholson, B. L., Staid, A., & Woodruff, D. L. (2019). Parmest:
  Parameter Estimation Via Pyomo. Computer Aided Chemical Engineering, 47, 41–46 (FOCAPD
  2019).
  https://www.osti.gov/servlets/purl/1761797
  This is a simplified re-implementation for teaching, using synthetic data.

PROBLEM

BOD measurements *y* (mg/L) at six times *t* (days) follow y = θ₁·(1 − e^(−θ₂·t)), where θ₁ is the ultimate BOD (asymptote) and θ₂ the rate constant.

| t (day) | 1 | 2 | 3 | 4 | 5 | 7 |
|---|---|---|---|---|---|---|
| y (mg/L) | 8.3 | 10.3 | 19.0 | 16.0 | 15.6 | 19.8 |

Estimate θ by least squares, then use bootstrap resampling to build 95% confidence intervals and check the correlation between parameters.

MODEL

    min over θ   Σ_e ( y_e − θ₁·(1 − exp(−θ₂·t_e)) )²         (sum of squared errors, SSE)
    Bootstrap:   resample the 6 experiments with replacement, re-estimate θ, repeat 200×

Concepts: parmest Experiment class, Suffix labels, theta_est, bootstrap confidence intervals, model-based data analysis
Solvers:  

Author: Mahir Absar Khan
"""
# Statistics.
import numpy as np
# parmest works with DataFrames.
import pandas as pd
# Plots.
import matplotlib.pyplot as plt
# Pyomo.
import pyomo.environ as pyo
# The parmest estimator.
import pyomo.contrib.parmest.parmest as parmest
# Base class describing one experiment.
from pyomo.contrib.parmest.experiment import Experiment

# The six measurements.
data = pd.DataFrame([[1, 8.3], [2, 10.3], [3, 19.0], [4, 16.0], [5, 15.6], [7, 19.8]], columns=["hour", "y"])

# One object per data point (experiment).
class BODExperiment(Experiment):
    def __init__(self, row):
        # Store this experiment's data.
        self.row = row
        self.model = None

    # Build the Pyomo model of ONE experiment.
    def create_model(self):
        m = pyo.ConcreteModel()
        # θ₁: declared as a Var (parmest will unfix it).
        m.asymptote = pyo.Var(initialize=15)
        # θ₂.
        m.rate = pyo.Var(initialize=0.5)
        # Unknown parameters start fixed; parmest frees them during estimation.
        m.asymptote.fix(); m.rate.fix()
        # Experiment input.
        m.hour = pyo.Param(initialize=float(self.row["hour"]))
        # Model prediction for this experiment.
        m.y = pyo.Var(initialize=float(self.row["y"]))
        # pyo.exp is Pyomo's exponential (works on variables).
        m.response = pyo.Constraint(expr=m.y == m.asymptote * (1 - pyo.exp(-m.rate * m.hour)))
        self.model = m

    # Tell parmest what is measured and what is unknown, via Suffixes.
    def label_model(self):
        m = self.model
        # LOCAL Suffix = metadata attached to components (not sent to a solver).
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        # Measured value for the output variable.
        m.experiment_outputs.update([(m.y, float(self.row["y"]))])
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        # Parameters to estimate.
        m.unknown_parameters.update((k, pyo.value(k)) for k in [m.asymptote, m.rate])

    # The method parmest calls.
    def get_labeled_model(self):
        self.create_model(); self.label_model()
        return self.model

# Six experiment objects.
exp_list = [BODExperiment(data.loc[i]) for i in range(len(data))]
# Estimator minimizing the sum of squared errors.
pest = parmest.Estimator(exp_list, obj_function="SSE")
# Solve the estimation NLP (Ipopt under the hood).
obj, theta = pest.theta_est()
print(f"SSE = {obj:.3f}")
print(f"θ₁ (asymptote) = {theta['asymptote']:.4f},  θ₂ (rate) = {theta['rate']:.4f}")

# 200 bootstrap re-estimations → DataFrame of θ samples.
boot = pest.theta_est_bootstrap(200, seed=7)
# Percentile 95% confidence intervals.
ci = boot.quantile([0.025, 0.975])
for k in ["asymptote", "rate"]:
    print(f"  95% CI {k:9s}: [{ci.loc[0.025, k]:.3f}, {ci.loc[0.975, k]:.3f}]")
# Resamples with few distinct days can give absurd fits.
odd = ((boot["rate"] > 3) | (boot["asymptote"] < 0)).sum()
print(f"Degenerate bootstrap fits (rate > 3 or negative asymptote): {odd} of {len(boot)}")
# Rank correlation is robust to those outliers.
print(f"Rank (Spearman) correlation θ₁–θ₂: {boot['asymptote'].corr(boot['rate'], method='spearman'):.2f}")

# Fit and parameter cloud.
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2))
tt = np.linspace(0, 8, 100)
# Thin grey curves: bootstrap fits.
for _, r in boot.sample(40, random_state=1).iterrows():
    a1.plot(tt, r["asymptote"] * (1 - np.exp(-r["rate"] * tt)), color="#cfd8dc", lw=0.8)
a1.plot(tt, theta["asymptote"] * (1 - np.exp(-theta["rate"] * tt)), color="#ff2e7e", lw=2, label="best fit")
a1.scatter(data["hour"], data["y"], color="#06222e", zorder=3, label="data"); a1.legend(fontsize=8); a1.set_xlabel("day")
a2.scatter(boot["asymptote"], boot["rate"], s=8, color="#06222e", alpha=0.5)
# Zoom on the central 96% of estimates.
a2.set_xlim(boot["asymptote"].quantile([0.02, 0.98])); a2.set_ylim(boot["rate"].quantile([0.02, 0.98]))
a2.set_xlabel("θ₁ asymptote"); a2.set_ylabel("θ₂ rate"); a2.set_title("bootstrap estimates", fontsize=9)
fig.tight_layout(); fig.savefig("r05_parmest.png", dpi=110)
