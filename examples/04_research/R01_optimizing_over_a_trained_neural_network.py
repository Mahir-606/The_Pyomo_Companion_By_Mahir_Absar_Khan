"""
The Pyomo Companion, Example R01 (Research)
Optimizing over a Trained Neural Network (OMLT, JMLR 2022)

Train a ReLU network as a surrogate of an expensive process, then find the input that
maximizes its prediction with a MILP.

Based on:
  Ceccon, F., Jalving, J., Haddad, J., Thebelt, A., Tsay, C., Laird, C. D., & Misener,
  R. (2022). OMLT: Optimization & Machine Learning Toolkit. Journal of Machine Learning
  Research, 23(349), 1–8.
  https://jmlr.org/papers/v23/22-0277.html
  This is a simplified re-implementation for teaching, using synthetic data.

PROBLEM

An expensive process (stand-in: a known nonlinear "yield" surface of two settings x₁, x₂ ∈ [−3, 3]) has been sampled 2,000 times with noise. Train a ReLU neural network on the data, then find the settings that maximize the network's predicted yield, with a certificate of global optimality *for the network*. Finally, compare with the true optimum.

MODEL

    Network:  z¹ = W¹x + b¹,  h¹ = max(0, z¹),  z² = W²h¹ + b²,  h² = max(0, z²),  ŷ = W³h² + b³
    
    ReLU h = max(0, z) with pre-activation bounds L ≤ z ≤ U (from interval arithmetic), binary s:
        h ≥ z,   h ≥ 0,   h ≤ z − L·(1 − s),   h ≤ U·s
        (if U ≤ 0 then h = 0;  if L ≥ 0 then h = z)
    
    maximize ŷ   over  x ∈ [−3, 3]²   → a MILP solved to global optimality

Concepts: ReLU big-M encoding, interval bound propagation, scikit-learn MLP, embedding ML surrogates in MILP
Solvers:  highs

Author: Mahir Absar Khan
"""
# Arrays and linear algebra.
import numpy as np
# scikit-learn's multilayer perceptron.
from sklearn.neural_network import MLPRegressor
# Import Pyomo.
import pyomo.environ as pyo

# Hidden "expensive process" (MATLAB's peaks function).
def true_yield(x1, x2):
    return (3 * (1 - x1) ** 2 * np.exp(-x1**2 - (x2 + 1) ** 2)
            - 10 * (x1 / 5 - x1**3 - x2**5) * np.exp(-x1**2 - x2**2)
            - np.exp(-(x1 + 1) ** 2 - x2**2) / 3)

# Reproducible data.
rng = np.random.default_rng(0)
# 2,000 sampled operating points.
X = rng.uniform(-3, 3, (2000, 2))
# Noisy measurements.
y = true_yield(X[:, 0], X[:, 1]) + rng.normal(0, 0.05, 2000)
# Two hidden layers of 25 ReLU neurons.
net = MLPRegressor(hidden_layer_sizes=(25, 25), activation="relu",
                   # Train on 80% of the data.
                   max_iter=4000, random_state=0).fit(X[:1600], y[:1600])
# Check fit quality on held-out data.
print(f"Test R² of the surrogate: {net.score(X[1600:], y[1600:]):.3f}")

# sklearn stores weights as (inputs × outputs); transpose to (outputs × inputs).
W = [w.T for w in net.coefs_]
# Bias vectors per layer.
b = net.intercepts_
# Input box.
lo, hi = np.full(2, -3.0), np.full(2, 3.0)
# Pre-activation bounds (L, U) for each hidden layer.
bounds = []
# Interval arithmetic through the hidden layers.
for k in range(len(W) - 1):
    # Split weights into positive and negative parts.
    Wp, Wn = np.clip(W[k], 0, None), np.clip(W[k], None, 0)
    # Smallest and largest possible z for inputs inside [lo, hi].
    L, U = Wp @ lo + Wn @ hi + b[k], Wp @ hi + Wn @ lo + b[k]
    bounds.append((L, U))
    # ReLU bounds become the next layer's input bounds.
    lo, hi = np.maximum(L, 0), np.maximum(U, 0)

# The optimization model.
m = pyo.ConcreteModel()
# Decision variables = network inputs.
m.x = pyo.Var(range(2), bounds=(-3, 3))
# One Block per hidden layer keeps the model organized.
m.layers = pyo.Block(range(len(W) - 1))
# Outputs of the previous layer (start: the inputs).
prev = [m.x[i] for i in range(2)]
# Build each hidden layer inside its block.
for k, blk in m.layers.items():
    L, U = bounds[k]
    n_k = W[k].shape[0]
    # Pre-activations with their computed bounds.
    blk.z = pyo.Var(range(n_k), bounds=lambda b_, j: (L[j], U[j]))
    # Post-activations h = max(0, z).
    blk.h = pyo.Var(range(n_k), bounds=lambda b_, j: (0, max(U[j], 0)))
    # Active (1) or inactive (0) neuron.
    blk.s = pyo.Var(range(n_k), within=pyo.Binary)
    # Affine part z = W h_prev + b.
    blk.lin = pyo.Constraint(range(n_k), rule=lambda b_, j:
        b_.z[j] == sum(float(W[k][j, i]) * prev[i] for i in range(len(prev))) + float(b[k][j]))
    # ReLU constraints, case by case.
    blk.relu = pyo.ConstraintList()
    for j in range(n_k):
        # Neuron is always off: h = 0.
        if U[j] <= 0:
            blk.relu.add(blk.h[j] == 0); blk.s[j].fix(0)
        # Neuron is always on: h = z.
        elif L[j] >= 0:
            blk.relu.add(blk.h[j] == blk.z[j]); blk.s[j].fix(1)
        # Undecided neuron: big-M encoding with tight, neuron-specific M values.
        else:
            blk.relu.add(blk.h[j] >= blk.z[j])
            blk.relu.add(blk.h[j] <= blk.z[j] - L[j] * (1 - blk.s[j]))
            blk.relu.add(blk.h[j] <= U[j] * blk.s[j])
    # Feed this layer's outputs forward.
    prev = [blk.h[j] for j in range(n_k)]
# Linear output layer.
m.yhat = pyo.Expression(expr=sum(float(W[-1][0, j]) * prev[j] for j in range(len(prev))) + float(b[-1][0]))
# Maximize predicted yield.
m.obj = pyo.Objective(expr=m.yhat, sense=pyo.maximize)

# Global optimum *of the network* via branch-and-bound.
res = pyo.SolverFactory("highs").solve(m)
xs = np.array([pyo.value(m.x[i]) for i in range(2)])
# Count binaries the solver actually branches on.
n_bin = sum(1 for v in m.component_data_objects(pyo.Var) if v.is_binary() and not v.fixed)
print(f"MILP status: {res.solver.termination_condition}, free binaries: {n_bin}")
print(f"Optimal settings x* = ({xs[0]:.3f}, {xs[1]:.3f})")
# Must agree: proves the encoding is exact.
print(f"Network prediction at x*: MILP {pyo.value(m.yhat):.3f} | sklearn {net.predict(xs[None])[0]:.3f}")
print(f"True yield at x*: {true_yield(*xs):.3f}")
# Dense grid for comparison (affordable only in 2-D!).
g = np.linspace(-3, 3, 601); G1, G2 = np.meshgrid(g, g)
T = true_yield(G1, G2); k_best = np.unravel_index(T.argmax(), T.shape)
print(f"True optimum (grid): {T.max():.3f} at ({G1[k_best]:.3f}, {G2[k_best]:.3f})")
