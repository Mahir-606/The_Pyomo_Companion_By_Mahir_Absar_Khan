@@@ r01
title: Optimizing over a Trained Neural Network (OMLT, JMLR 2022)
concepts: ReLU big-M encoding, interval bound propagation, scikit-learn MLP, embedding ML surrogates in MILP
summary: Train a ReLU network as a surrogate of an expensive process, then find the input that maximizes its prediction with a MILP.
paper: Ceccon, F., Jalving, J., Haddad, J., Thebelt, A., Tsay, C., Laird, C. D., & Misener, R. (2022). OMLT: Optimization & Machine Learning Toolkit. Journal of Machine Learning Research, 23(349), 1–8.
link: https://jmlr.org/papers/v23/22-0277.html
@@@
## The paper
OMLT is an open-source package that takes trained neural networks and gradient-boosted trees and writes them into **Pyomo** as variables and constraints, so they can sit inside larger optimization problems. Use cases include verifying networks, maximizing acquisition functions in Bayesian optimization, and using ML models as **surrogates** of expensive engineering models. The paper's example switches between several encodings of the same ReLU network (complementarity, big-M, partition) with one line of code.

Here we implement the **big-M ReLU encoding by hand** in plain Pyomo. That is exactly what OMLT automates, and doing it once teaches you what happens inside the toolkit.

## Problem
An expensive process (stand-in: a known nonlinear "yield" surface of two settings x₁, x₂ ∈ [−3, 3]) has been sampled 2,000 times with noise. Train a ReLU neural network on the data, then find the settings that **maximize the network's predicted yield**, with a certificate of global optimality *for the network*. Finally, compare with the true optimum.

## Mathematical model
```model
Network:  z¹ = W¹x + b¹,  h¹ = max(0, z¹),  z² = W²h¹ + b²,  h² = max(0, z²),  ŷ = W³h² + b³

ReLU h = max(0, z) with pre-activation bounds L ≤ z ≤ U (from interval arithmetic), binary s:
    h ≥ z,   h ≥ 0,   h ≤ z − L·(1 − s),   h ≤ U·s
    (if U ≤ 0 then h = 0;  if L ≥ 0 then h = z)

maximize ŷ   over  x ∈ [−3, 3]²   → a MILP solved to global optimality
```

## Code
```python
import numpy as np                                                              #: Arrays and linear algebra.
from sklearn.neural_network import MLPRegressor                                 #: scikit-learn's multilayer perceptron.
import pyomo.environ as pyo                                                     #: Import Pyomo.
                                                                                
def true_yield(x1, x2):                                                         #: Hidden "expensive process" (MATLAB's peaks function).
    return (3 * (1 - x1) ** 2 * np.exp(-x1**2 - (x2 + 1) ** 2)                  
            - 10 * (x1 / 5 - x1**3 - x2**5) * np.exp(-x1**2 - x2**2)            
            - np.exp(-(x1 + 1) ** 2 - x2**2) / 3)                               
                                                                                
rng = np.random.default_rng(0)                                                  #: Reproducible data.
X = rng.uniform(-3, 3, (2000, 2))                                               #: 2,000 sampled operating points.
y = true_yield(X[:, 0], X[:, 1]) + rng.normal(0, 0.05, 2000)                    #: Noisy measurements.
net = MLPRegressor(hidden_layer_sizes=(25, 25), activation="relu",              #: Two hidden layers of 25 ReLU neurons.
                   max_iter=4000, random_state=0).fit(X[:1600], y[:1600])       #: Train on 80% of the data.
print(f"Test R² of the surrogate: {net.score(X[1600:], y[1600:]):.3f}")        #: Check fit quality on held-out data.
                                                                                
W = [w.T for w in net.coefs_]                                                   #: sklearn stores weights as (inputs × outputs); transpose to (outputs × inputs).
b = net.intercepts_                                                             #: Bias vectors per layer.
lo, hi = np.full(2, -3.0), np.full(2, 3.0)                                      #: Input box.
bounds = []                                                                     #: Pre-activation bounds (L, U) for each hidden layer.
for k in range(len(W) - 1):                                                     #: Interval arithmetic through the hidden layers.
    Wp, Wn = np.clip(W[k], 0, None), np.clip(W[k], None, 0)                     #: Split weights into positive and negative parts.
    L, U = Wp @ lo + Wn @ hi + b[k], Wp @ hi + Wn @ lo + b[k]                   #: Smallest and largest possible z for inputs inside [lo, hi].
    bounds.append((L, U))                                                       
    lo, hi = np.maximum(L, 0), np.maximum(U, 0)                                 #: ReLU bounds become the next layer's input bounds.
                                                                                
m = pyo.ConcreteModel()                                                         #: The optimization model.
m.x = pyo.Var(range(2), bounds=(-3, 3))                                         #: Decision variables = network inputs.
m.layers = pyo.Block(range(len(W) - 1))                                         #: One Block per hidden layer keeps the model organized.
prev = [m.x[i] for i in range(2)]                                               #: Outputs of the previous layer (start: the inputs).
for k, blk in m.layers.items():                                                 #: Build each hidden layer inside its block.
    L, U = bounds[k]                                                            
    n_k = W[k].shape[0]                                                         
    blk.z = pyo.Var(range(n_k), bounds=lambda b_, j: (L[j], U[j]))              #: Pre-activations with their computed bounds.
    blk.h = pyo.Var(range(n_k), bounds=lambda b_, j: (0, max(U[j], 0)))         #: Post-activations h = max(0, z).
    blk.s = pyo.Var(range(n_k), within=pyo.Binary)                              #: Active (1) or inactive (0) neuron.
    blk.lin = pyo.Constraint(range(n_k), rule=lambda b_, j:                     #: Affine part z = W h_prev + b.
        b_.z[j] == sum(float(W[k][j, i]) * prev[i] for i in range(len(prev))) + float(b[k][j]))
    blk.relu = pyo.ConstraintList()                                             #: ReLU constraints, case by case.
    for j in range(n_k):                                                        
        if U[j] <= 0:                                                           #: Neuron is always off: h = 0.
            blk.relu.add(blk.h[j] == 0); blk.s[j].fix(0)                        
        elif L[j] >= 0:                                                         #: Neuron is always on: h = z.
            blk.relu.add(blk.h[j] == blk.z[j]); blk.s[j].fix(1)                 
        else:                                                                   #: Undecided neuron: big-M encoding with tight, neuron-specific M values.
            blk.relu.add(blk.h[j] >= blk.z[j])                                  
            blk.relu.add(blk.h[j] <= blk.z[j] - L[j] * (1 - blk.s[j]))          
            blk.relu.add(blk.h[j] <= U[j] * blk.s[j])                           
    prev = [blk.h[j] for j in range(n_k)]                                       #: Feed this layer's outputs forward.
m.yhat = pyo.Expression(expr=sum(float(W[-1][0, j]) * prev[j] for j in range(len(prev))) + float(b[-1][0]))  #: Linear output layer.
m.obj = pyo.Objective(expr=m.yhat, sense=pyo.maximize)                          #: Maximize predicted yield.
                                                                                
res = pyo.SolverFactory("highs").solve(m)                                       #: Global optimum *of the network* via branch-and-bound.
xs = np.array([pyo.value(m.x[i]) for i in range(2)])                            
n_bin = sum(1 for v in m.component_data_objects(pyo.Var) if v.is_binary() and not v.fixed)  #: Count binaries the solver actually branches on.
print(f"MILP status: {res.solver.termination_condition}, free binaries: {n_bin}")
print(f"Optimal settings x* = ({xs[0]:.3f}, {xs[1]:.3f})")                      
print(f"Network prediction at x*: MILP {pyo.value(m.yhat):.3f} | sklearn {net.predict(xs[None])[0]:.3f}")  #: Must agree: proves the encoding is exact.
print(f"True yield at x*: {true_yield(*xs):.3f}")                               
g = np.linspace(-3, 3, 601); G1, G2 = np.meshgrid(g, g)                         #: Dense grid for comparison (affordable only in 2-D!).
T = true_yield(G1, G2); k_best = np.unravel_index(T.argmax(), T.shape)          
print(f"True optimum (grid): {T.max():.3f} at ({G1[k_best]:.3f}, {G2[k_best]:.3f})")
```

## Understanding the result
The MILP's prediction at x* matches scikit-learn's to machine precision, so the encoding is **exact**, not an approximation. The solver proves no other input gives a higher *predicted* yield. The true yield at x* is close to the true optimum, and the remaining gap is surrogate error, not optimization error. Research takeaways:

- **Bounds are everything.** Tight pre-activation bounds give small big-M values and fast solves. OMLT and the literature use interval arithmetic or optimization-based bound tightening (OBBT).
- **Neurons that are always on or off need no binary.** Only the undecided ones make the problem hard, which is why sparse or regularized networks optimize faster.
- In OMLT the whole middle section of this code becomes a few lines: load the network, choose a formulation (e.g., `ReluBigMFormulation`), attach it to an `OmltBlock`.

## Try it yourself
- Add a constraint that x must stay near the training data (e.g., x₁ + x₂ ≤ 2) and re-solve.
- Retrain with (50, 50) neurons and compare the number of free binaries and solve time.

@@@ r02
title: Mixed-Integer Optimization with Constraint Learning (OptiCL, Operations Research 2025)
concepts: learned constraints from logistic regression, trust region via convex hull, prescriptive analytics evaluation
summary: Plan a food basket where "palatability" is not a formula but a model learned from survey data, with a trust region to avoid extrapolation.
paper: Maragno, D., Wiberg, H., Bertsimas, D., Birbil, Ş. İ., den Hertog, D., & Fajemisin, A. O. (2025). Mixed-Integer Optimization with Constraint Learning. Operations Research, 73(2), 1011–1028.
link: https://arxiv.org/abs/2111.04469
@@@
## The paper
The paper proposes an end-to-end pipeline in which some **constraints or objectives are learned from data** with machine learning and then embedded in a mixed-integer optimization model. Two safeguards against bad learned models: a **trust region** (the convex hull of the observed data, so the optimizer cannot exploit regions where the ML model never saw data) and **ensembles**. The method is released as the Python package OptiCL, which builds its optimization models with Pyomo. One case study is a **World Food Programme** food-basket problem in which a palatability requirement is learned rather than written by hand.

## Problem
A humanitarian agency designs a daily ration (grams per person) from eight commodities. It must meet **2,100 kcal, 52.5 g protein and 40 g fat** at minimum cost. Nutrition is a formula, but **acceptability** is not: the agency has 500 historical rations that recipients rated acceptable or not. (The data here is synthetic: a hidden "true" acceptance model generates the labels, which lets us check the answers.) Learn acceptability with **logistic regression**, require a predicted acceptance probability ≥ 0.7, and compare three plans: cost-only, with the learned constraint, and with the learned constraint plus trust region.

## Mathematical model
```model
minimize   Σ_f cost[f]·g[f]/1000
s.t.       nutrition:  Σ_f n[f,k]·g[f]/100 ≥ req[k]                      ∀ k
           learned:    β₀ + Σ_f β_f·g[f]/100 ≥ log(0.7/0.3)               (logit of P(accept) ≥ 0.7)
           trust:      g = Σ_i λ_i·G_i,   Σ_i λ_i = 1,   λ ≥ 0             (inside the convex hull of observed rations)
```

## Code
```python
import numpy as np                                                                 #: Data generation.
import pandas as pd                                                                #: Result table.
from sklearn.linear_model import LogisticRegression                               #: The learned constraint model.
import pyomo.environ as pyo                                                        #: Import Pyomo.
                                                                                   
foods = ["maize", "rice", "sorghum", "beans", "lentils", "oil", "sugar", "milk"]   #: Commodities.
cost = np.array([0.35, 0.60, 0.30, 0.80, 0.90, 1.60, 0.70, 3.00])                  #: $ per kg (illustrative).
nutr = np.array([[350, 360, 335, 335, 340, 885, 400, 360],                        #: kcal per 100 g.
                 [9, 7, 11, 20, 24, 0, 0, 36],                                     #: protein g per 100 g.
                 [4, 0.5, 3, 1.5, 1, 100, 0, 1]])                                  #: fat g per 100 g.
req = np.array([2100, 52.5, 40])                                                   #: Daily requirements.
pref = np.array([250, 100, 50, 60, 40, 30, 20, 10])                                #: Typical ration (g) recipients are used to.
                                                                                   
rng = np.random.default_rng(1)                                                     #: Synthetic survey.
G = pref * rng.lognormal(0, 0.35, (500, 8))                                        #: 500 historical rations scattered around the typical one.
taste = np.array([1.0, 1.5, -2.5, 0.5, 0.3, 2.0, 1.0, 0.5])                        #: Hidden taste weights (unknown to the planner): sorghum is disliked.
def true_logit(g):                                                                 #: Hidden truth, used ONLY to simulate survey data and to grade plans.
    return 1.0 + (taste * (g - pref) / 100).sum(-1) - 0.0001 * (((g - pref) / np.sqrt(pref / 50)) ** 2).sum(-1)  #: Linear tastes plus a sharp drop for rations far from habits.
accepted = rng.uniform(size=500) < 1 / (1 + np.exp(-true_logit(G)))                #: Survey labels (accepted or not).
clf = LogisticRegression(max_iter=5000).fit(G / 100, accepted)                     #: Learn P(accept | ration) from data (features in units of 100 g).
beta0, beta = float(clf.intercept_[0]), clf.coef_[0]                               #: Learned coefficients become constraint coefficients.
print(f"Survey: {accepted.mean():.0%} accepted; logistic model training accuracy {clf.score(G / 100, accepted):.0%}")
                                                                                   
def plan(learned=False, trust=False):                                              #: Build and solve one of the three planning models.
    m = pyo.ConcreteModel()                                                        
    m.F = pyo.RangeSet(0, 7)                                                       
    m.g = pyo.Var(m.F, bounds=(0, 600))                                            #: Grams of each commodity.
    m.cost = pyo.Objective(expr=sum(float(cost[f]) * m.g[f] / 1000 for f in m.F))  #: Daily cost in $.
    m.nutrition = pyo.Constraint(range(3), rule=lambda m, k:                       
        sum(float(nutr[k, f]) * m.g[f] / 100 for f in m.F) >= float(req[k]))       
    if learned:                                                                    #: Embed the trained classifier as a linear constraint on its logit.
        m.palatable = pyo.Constraint(expr=beta0 + sum(float(beta[f]) * m.g[f] / 100 for f in m.F) >= np.log(0.7 / 0.3))
    if trust:                                                                      #: Trust region: the ration must be a convex combination of observed rations.
        m.I = pyo.RangeSet(0, len(G) - 1)                                          
        m.lam = pyo.Var(m.I, within=pyo.NonNegativeReals)                          #: Weights λ_i on the 500 observed rations.
        m.convex = pyo.Constraint(expr=sum(m.lam[i] for i in m.I) == 1)            
        m.hull = pyo.Constraint(m.F, rule=lambda m, f: m.g[f] == sum(float(G[i, f]) * m.lam[i] for i in m.I))
    pyo.SolverFactory("highs").solve(m)                                            
    return np.array([pyo.value(m.g[f]) for f in m.F]), pyo.value(m.cost)           
                                                                                   
rows = []                                                                          #: Evaluate each plan with both the learned and the hidden "true" model.
for name, kw in [("cost only", {}), ("+ learned", dict(learned=True)), ("+ learned + trust region", dict(learned=True, trust=True))]:
    g, c = plan(**kw)                                                              
    p_model = clf.predict_proba(g[None] / 100)[0, 1]                               #: What the ML model believes.
    t = true_logit(g)                                                              #: What is actually true (only knowable in a simulation).
    rows.append([name, round(c, 3), f"{p_model:.0%}", f"{1 / (1 + np.exp(-t)):.0%}"] + list(np.round(g).astype(int)))
print(pd.DataFrame(rows, columns=["plan", "$/day", "P(accept) model", "P(accept) true"] + foods).to_string(index=False))
```

## Understanding the result
The **cost-only** plan is cheap but leans on one or two commodities, so few recipients would accept it. Adding the **learned constraint** makes the model *believe* the plan is acceptable. But a linear logistic model extrapolates: the optimizer pushes into rations unlike any observed, where the model is confidently wrong. The **trust region** keeps the plan inside the data, so the model's prediction and the true acceptance agree. This is the paper's core argument: when constraints are learned, restrict decisions to where the learner is trustworthy.

## Try it yourself
- Replace logistic regression with a small ReLU network and embed it as in Example R1.
- Use only the *accepted* rations for the convex hull and compare cost and true acceptance.

@@@ r03
title: Predict-then-Optimize with SPO+ (PyEPO, Math. Programming Computation 2024)
concepts: shortest-path LP with mutable costs, two-stage vs end-to-end learning, SPO+ subgradient, normalized regret
summary: Learn arc costs from features and compare a standard regression with decision-focused SPO+ training, using Pyomo as the solver oracle.
paper: Tang, B., & Khalil, E. B. (2024). PyEPO: A PyTorch-based end-to-end predict-then-optimize library for linear and integer programming. Mathematical Programming Computation.
link: https://arxiv.org/abs/2206.14234
@@@
## The paper
In many problems the objective coefficients (travel times, demands, returns) are unknown at decision time but can be **predicted from features**. The usual two-stage approach trains a regressor for accuracy, then optimizes. **End-to-end predict-then-optimize** trains the regressor for the quality of the *decisions* it induces. PyEPO is a PyTorch library implementing these methods, including the **SPO+ loss** and differentiable black-box solvers. It provides interfaces to GurobiPy and **Pyomo** for defining the optimization problem, and its experiments include a 5×5 grid **shortest path** problem with synthetic features and a polynomial degree parameter controlling model misspecification.

## Problem
On a 5×5 grid, travel from the top-left to the bottom-right corner moving only right or down (40 arcs). Arc costs depend nonlinearly (polynomial degree 6) on a 5-dimensional feature vector, plus multiplicative noise, following the PyEPO data recipe. With 400 training samples:

1. **Two-stage:** fit linear regression (minimize squared cost error), then optimize.
2. **SPO+:** fit the same linear model by subgradient descent on the SPO+ loss, solving an LP with Pyomo at every step.

Compare **normalized regret** on 200 test instances: the extra cost of the chosen path relative to the best path in hindsight.

## Mathematical model
```model
Decision (LP, totally unimodular):   min_w  ĉᵀw   s.t.  flow conservation on the grid,  0 ≤ w ≤ 1

Regret(ĉ, c) = cᵀw*(ĉ) − cᵀw*(c)                 normalized: Σ regret / Σ cᵀw*(c)
SPO+ loss subgradient for ĉ = Bx:   g = 2·( w*(c) − w*(2ĉ − c) )·xᵀ
```

## Code
```python
import numpy as np                                                                 #: Data and linear algebra.
from sklearn.linear_model import LinearRegression                                 #: Two-stage baseline.
import pyomo.environ as pyo                                                        #: Import Pyomo.
                                                                                   
grid = 5                                                                           #: 5 × 5 nodes.
nodes = [(r, c) for r in range(grid) for c in range(grid)]                         
arcs = [((r, c), (r, c + 1)) for r, c in nodes if c < grid - 1] + \
       [((r, c), (r + 1, c)) for r, c in nodes if r < grid - 1]                    #: 20 "right" + 20 "down" arcs.
d, p, deg, noise = len(arcs), 5, 6, 0.2                                            #: Arcs, features, polynomial degree (6 = strongly nonlinear), noise half-width.
                                                                                   
rng = np.random.default_rng(42)                                                    #: PyEPO-style data generation.
B_true = rng.binomial(1, 0.5, (d, p))                                              #: Hidden feature-to-cost map.
def gen(n):                                                                        
    X = rng.normal(0, 1, (n, p))                                                   
    C = ((X @ B_true.T / np.sqrt(p) + 3) ** deg / 3.5**deg + 1) * rng.uniform(1 - noise, 1 + noise, (n, d))  #: Nonlinear costs: a linear model is misspecified.
    return X, C                                                                    
Xtr, Ctr = gen(400); Xte, Cte = gen(200)                                           #: 400 training and 200 test instances.                                           
                                                                                   
m = pyo.ConcreteModel()                                                            #: ONE shortest-path model reused thousands of times.
m.A = pyo.RangeSet(0, d - 1)                                                       
m.c = pyo.Param(m.A, mutable=True, initialize=1.0)                                 #: Arc costs as mutable Params: changed before every solve.
m.w = pyo.Var(m.A, bounds=(0, 1))                                                  #: Flow on each arc. The LP solution is integral (TU matrix).
m.obj = pyo.Objective(expr=sum(m.c[a] * m.w[a] for a in m.A))                      
def net_out(n):                                                                    #: Out-flow minus in-flow at node n.
    return sum(m.w[a] for a in m.A if arcs[a][0] == n) - sum(m.w[a] for a in m.A if arcs[a][1] == n)
m.flow = pyo.Constraint(nodes, rule=lambda m, r, c:                                #: Source sends 1 unit, sink receives 1 unit.
    net_out((r, c)) == (1 if (r, c) == (0, 0) else -1 if (r, c) == (grid - 1, grid - 1) else 0))
opt = pyo.SolverFactory("appsi_highs")                                             #: APPSI interface: fast incremental re-solves when only Params change.
                                                                                   
def solve(cost):                                                                   #: The "optimization oracle" w*(c).
    for a in m.A:                                                                  
        m.c[a] = float(cost[a])                                                    #: Update costs (can be negative for 2ĉ − c, which is fine for an LP on a DAG).
    opt.solve(m)                                                                   
    return np.array([pyo.value(m.w[a]) for a in m.A])                              
                                                                                   
def regret(model_fn, X, C):                                                        #: Normalized regret of a predictor on a dataset.
    num = den = 0.0                                                                
    for x, c in zip(X, C):                                                         
        w_hat, w_opt = solve(model_fn(x)), solve(c)                                
        num += c @ w_hat - c @ w_opt; den += c @ w_opt                             
    return num / den                                                               
                                                                                   
ls = LinearRegression().fit(Xtr, Ctr)                                              #: 1) Two-stage: minimize squared error of cost predictions.
print(f"Two-stage linear regression : test regret {regret(lambda x: ls.predict(x[None])[0], Xte, Cte):6.2%}")
                                                                                   
W_opt = np.array([solve(c) for c in Ctr])                                          #: 2) SPO+: precompute w*(c) for every training sample.
B, b0 = ls.coef_.copy(), ls.intercept_.copy()                                      #: Warm start from the regression solution.
B_avg, b_avg, n_avg = np.zeros_like(B), np.zeros_like(b0), 0                       #: Running average of iterates (Polyak averaging smooths SGD noise).
for epoch in range(5):                                                             
    lr = 0.005 / (1 + 0.5 * epoch)                                                 #: Small, decaying step size.
    for i in np.random.default_rng(epoch).permutation(len(Xtr)):                   #: Stochastic subgradient descent over shuffled samples.
        c_hat = B @ Xtr[i] + b0                                                    
        g = 2 * (W_opt[i] - solve(2 * c_hat - Ctr[i]))                             #: SPO+ subgradient w.r.t. ĉ: one LP solve per step.
        B -= lr * np.outer(g, Xtr[i]); b0 -= lr * g                                #: Chain rule through ĉ = Bx + b0.
        if epoch >= 1:                                                             
            B_avg += B; b_avg += b0; n_avg += 1                                    #: Accumulate iterates after a burn-in epoch.
B_avg, b_avg = B_avg / n_avg, b_avg / n_avg                                        
print(f"SPO+ (same linear model)    : test regret {regret(lambda x: B_avg @ x + b_avg, Xte, Cte):6.2%}")
print(f"LP solves performed by the SPO+ loop: {5 * len(Xtr)}")                    
```

## Understanding the result
The regression is trained to predict *costs* accurately. Under strong misspecification (degree-6 truth, linear model) it usually picks a good path but makes costly mistakes. SPO+ trains **the same linear model** to make good *decisions*, and cuts test regret by about a third. In our experiments the advantage shrinks with a well-specified model or very noisy costs, matching the pattern PyEPO reports. Pyomo plays the role of the **solver oracle**: one model, mutable cost Params, thousands of fast re-solves. PyEPO wraps exactly this pattern in a PyTorch autograd function so the oracle can sit inside any neural network.

## Try it yourself
- Set `deg = 1` (well-specified). Does SPO+ still beat regression?
- Replace the linear model with a two-layer network in PyTorch and use the same subgradient as its loss gradient.

@@@ r04
title: Two-Stage Stochastic Programming with mpi-sppy (Math. Programming Computation 2023)
concepts: scenario_creator, attach_root_node, ExtensiveForm, EVPI and VSS analysis, fixing first-stage decisions
summary: The farmer's planting problem under yield uncertainty, solved with mpi-sppy's real API, plus the standard value-of-information analysis.
paper: Knueven, B., Mildebrath, D., Muir, C., Siirola, J. D., Watson, J.-P., & Woodruff, D. L. (2023). A parallel hub-and-spoke system for large-scale scenario-based optimization under uncertainty. Mathematical Programming Computation, 15, 591–619.
link: https://github.com/Pyomo/mpi-sppy
@@@
## The paper
mpi-sppy is an open-source library, built on **Pyomo** and MPI, for solving scenario-based stochastic programs on parallel computers. Its "hub-and-spoke" design lets one algorithm (e.g., progressive hedging) run as the hub while spokes compute inner and outer bounds in parallel. The paper demonstrates scalability on very large stochastic unit-commitment instances. The user writes a **scenario_creator** function that returns one Pyomo model per scenario, and the same function drives the extensive form, progressive hedging and the bounding spokes.

## Problem
The classic **farmer problem** (Birge & Louveaux), which ships as an mpi-sppy example. A farmer has **500 acres** for wheat, corn and sugar beets and must plant **before** knowing the weather. Yields are 20% below average, average, or 20% above, each with probability 1/3. After harvest the farmer must feed cattle (200 t wheat, 240 t corn), buying any shortfall at a premium, and can sell surplus. Beets sell at $36/t up to a 6,000 t quota and only $10/t beyond. Find the planting plan that minimizes expected cost, and report **EVPI** and **VSS**.

| | Wheat | Corn | Beets |
|---|---|---|---|
| Average yield (t/acre) | 2.5 | 3 | 20 |
| Planting cost ($/acre) | 150 | 230 | 260 |
| Selling price ($/t) | 170 | 150 | 36 (≤ 6,000 t), 10 above |
| Purchase price ($/t) | 238 | 210 | – |
| Cattle requirement (t) | 200 | 240 | – |

## Mathematical model
```model
First stage:  acres[c] ≥ 0,  Σ_c acres[c] ≤ 500
Scenario s:   yield_s[c]·acres[c] + buy_s[c] − sell_s[c] − sell_hi_s[c] ≥ req[c]
              sell_s[beets] ≤ 6000
minimize  Σ_c plant[c]·acres[c] + Σ_s π_s·( Σ_c buy_price[c]·buy_s[c] − sell_price[c]·sell_s[c] − 10·sell_hi_s[beets] )
```

## Code
```python
import pyomo.environ as pyo                                                       #: Pyomo.
import mpisppy.utils.sputils as sputils                                           #: mpi-sppy utilities (scenario tree helpers).
from mpisppy.opt.ef import ExtensiveForm                                          #: Builds and solves the extensive form.
                                                                                  
CROPS = ["wheat", "corn", "beets"]                                                #: Crops.
YIELD = {"wheat": 2.5, "corn": 3.0, "beets": 20.0}                                #: Average yields.
PLANT = {"wheat": 150, "corn": 230, "beets": 260}                                 #: Planting cost per acre.
SELL = {"wheat": 170, "corn": 150, "beets": 36}                                   #: Selling price (beets: within quota).
BUY = {"wheat": 238, "corn": 210, "beets": 0}                                     #: Purchase price (beets cannot be bought).
REQ = {"wheat": 200, "corn": 240, "beets": 0}                                     #: Cattle feed requirements.
SCEN = {"below": 0.8, "average": 1.0, "above": 1.2}                               #: Scenario name → yield multiplier.
                                                                                  
def scenario_creator(scenario_name, prob=None):                                   #: **The mpi-sppy contract**: name in, Pyomo model out.
    mult = SCEN[scenario_name]                                                    
    m = pyo.ConcreteModel(name=scenario_name)                                     
    m.C = pyo.Set(initialize=CROPS)                                               
    m.acres = pyo.Var(m.C, within=pyo.NonNegativeReals)                           #: First-stage decision (same in every scenario).
    m.buy = pyo.Var(m.C, within=pyo.NonNegativeReals)                             #: Second-stage decisions...
    m.sell = pyo.Var(m.C, within=pyo.NonNegativeReals)                            
    m.sell_hi = pyo.Var(m.C, within=pyo.NonNegativeReals)                         #: ...sales above the beet quota.
    m.land = pyo.Constraint(expr=sum(m.acres[c] for c in m.C) <= 500)             
    m.balance = pyo.Constraint(m.C, rule=lambda m, c:                             
        mult * YIELD[c] * m.acres[c] + m.buy[c] - m.sell[c] - m.sell_hi[c] >= REQ[c])
    m.quota = pyo.Constraint(expr=m.sell["beets"] <= 6000)                        
    m.no_buy_beets = pyo.Constraint(expr=m.buy["beets"] == 0)                     
    m.no_hi = pyo.Constraint(expr=m.sell_hi["wheat"] + m.sell_hi["corn"] == 0)    #: Only beets have an above-quota market.
    m.first_stage_cost = pyo.Expression(expr=sum(PLANT[c] * m.acres[c] for c in m.C))
    m.second_stage_cost = pyo.Expression(expr=sum(BUY[c] * m.buy[c] - SELL[c] * m.sell[c] for c in m.C) - 10 * m.sell_hi["beets"])
    m.obj = pyo.Objective(expr=m.first_stage_cost + m.second_stage_cost)          #: Each scenario model has the full (first + second stage) objective.
    sputils.attach_root_node(m, m.first_stage_cost, [m.acres])                    #: Tell mpi-sppy which variables are first-stage (non-anticipative).
    m._mpisppy_probability = prob if prob is not None else 1 / len(SCEN)          #: Scenario probability.
    return m                                                                      
                                                                                  
ef = ExtensiveForm({"solver": "highs"}, list(SCEN), scenario_creator)             #: Build the extensive form from all scenarios.
ef.solve_extensive_form()                                                         #: One big LP with non-anticipativity linking the scenarios.
RP = ef.get_objective_value()                                                     #: Recourse-problem value (expected cost).
root = ef.get_root_solution()                                                    #: First-stage solution as {variable name: value}.
acres = {c: root[f"acres[{c}]"] for c in CROPS}                                   #: Pick out the acreage per crop by its Pyomo name.
print("Stochastic plan:", {c: round(a) for c, a in acres.items()}, f" expected profit = {-RP:,.0f}")
                                                                                  
solver = pyo.SolverFactory("highs")                                               
def solve_single(name, fixed=None, prob=1.0):                                     #: Solve one scenario alone, optionally with planting fixed.
    m = scenario_creator(name, prob)                                              
    if fixed:                                                                     
        for c in CROPS:                                                           
            m.acres[c].fix(fixed[c])                                              #: Fix first-stage decisions → evaluate a given plan.
    solver.solve(m)                                                               
    return pyo.value(m.obj), {c: pyo.value(m.acres[c]) for c in CROPS}            
                                                                                  
WS = sum(solve_single(s)[0] for s in SCEN) / len(SCEN)                            #: Wait-and-see: perfect foresight per scenario, averaged.
_, ev_plan = solve_single("average")                                              #: Expected-value plan: optimize for average yields.
EEV = sum(solve_single(s, fixed=ev_plan)[0] for s in SCEN) / len(SCEN)            #: Evaluate the EV plan under uncertainty.
print("Mean-value plan:", {c: round(a) for c, a in ev_plan.items()})              
print(f"WS = {-WS:,.0f}   RP = {-RP:,.0f}   EEV = {-EEV:,.0f}   (expected profits)")
print(f"EVPI = RP − WS = {RP - WS:,.0f}    VSS = EEV − RP = {EEV - RP:,.0f}")     #: Minimization convention: EVPI = RP − WS, VSS = EEV − RP.
```

## Understanding the result
The stochastic plan (170 acres wheat, 80 corn, 250 beets) hedges: it plants **exactly** enough beets to fill the 6,000 t quota in an average year and keeps enough wheat and corn to avoid expensive purchases in bad years. The textbook values are reproduced exactly: expected profit **108,390**, EVPI **7,016** and VSS **1,150**. In practice the same `scenario_creator` scales from 3 scenarios to thousands. Change one line to run progressive hedging in parallel with `mpiexec`, with the hub-and-spoke bounds from the paper.

## Try it yourself
- Use 30 scenarios with yield multipliers drawn from a normal distribution, and watch EVPI and VSS change.
- Run progressive hedging: `from mpisppy.opt.ph import PH` with options `PHIterLimit`, `defaultPHrho`, `convthresh`.

@@@ r05
title: Parameter Estimation with Uncertainty using parmest (Pyomo contrib)
concepts: parmest Experiment class, Suffix labels, theta_est, bootstrap confidence intervals, model-based data analysis
summary: Estimate kinetic parameters from experimental data and quantify their uncertainty by bootstrap, using Pyomo's parmest exactly as in the paper.
paper: Klise, K. A., Nicholson, B. L., Staid, A., & Woodruff, D. L. (2019). Parmest: Parameter Estimation Via Pyomo. Computer Aided Chemical Engineering, 47, 41–46 (FOCAPD 2019).
link: https://www.osti.gov/servlets/purl/1761797
@@@
## The paper
parmest is a Python package inside Pyomo for **model-based parameter estimation** from experimental data, together with characterization of the **uncertainty** of the estimates: confidence regions from multivariate distributions, likelihood-ratio tests, **bootstrap resampling** and parallel processing. Each experiment is a Pyomo model, and parmest assembles them into one estimation problem (structurally a two-stage stochastic program, one scenario per experiment). The **Rooney–Biegler** biochemical oxygen demand (BOD) example is a standard test case in parmest's documentation.

## Problem
BOD measurements *y* (mg/L) at six times *t* (days) follow y = θ₁·(1 − e^(−θ₂·t)), where θ₁ is the ultimate BOD (asymptote) and θ₂ the rate constant.

| t (day) | 1 | 2 | 3 | 4 | 5 | 7 |
|---|---|---|---|---|---|---|
| y (mg/L) | 8.3 | 10.3 | 19.0 | 16.0 | 15.6 | 19.8 |

Estimate θ by least squares, then use **bootstrap** resampling to build 95% confidence intervals and check the correlation between parameters.

## Mathematical model
```model
min over θ   Σ_e ( y_e − θ₁·(1 − exp(−θ₂·t_e)) )²         (sum of squared errors, SSE)
Bootstrap:   resample the 6 experiments with replacement, re-estimate θ, repeat 200×
```

## Code
```python
import numpy as np                                                                #: Statistics.
import pandas as pd                                                               #: parmest works with DataFrames.
import matplotlib.pyplot as plt                                                   #: Plots.
import pyomo.environ as pyo                                                       #: Pyomo.
import pyomo.contrib.parmest.parmest as parmest                                   #: The parmest estimator.
from pyomo.contrib.parmest.experiment import Experiment                           #: Base class describing one experiment.
                                                                                  
data = pd.DataFrame([[1, 8.3], [2, 10.3], [3, 19.0], [4, 16.0], [5, 15.6], [7, 19.8]], columns=["hour", "y"])  #: The six measurements.
                                                                                  
class BODExperiment(Experiment):                                                  #: One object per data point (experiment).
    def __init__(self, row):                                                      
        self.row = row                                                            #: Store this experiment's data.
        self.model = None                                                         
                                                                                  
    def create_model(self):                                                       #: Build the Pyomo model of ONE experiment.
        m = pyo.ConcreteModel()                                                   
        m.asymptote = pyo.Var(initialize=15)                                      #: θ₁: declared as a Var (parmest will unfix it).
        m.rate = pyo.Var(initialize=0.5)                                          #: θ₂.
        m.asymptote.fix(); m.rate.fix()                                           #: Unknown parameters start fixed; parmest frees them during estimation.
        m.hour = pyo.Param(initialize=float(self.row["hour"]))                    #: Experiment input.
        m.y = pyo.Var(initialize=float(self.row["y"]))                            #: Model prediction for this experiment.
        m.response = pyo.Constraint(expr=m.y == m.asymptote * (1 - pyo.exp(-m.rate * m.hour)))  #: pyo.exp is Pyomo's exponential (works on variables).
        self.model = m                                                            
                                                                                  
    def label_model(self):                                                        #: Tell parmest what is measured and what is unknown, via Suffixes.
        m = self.model                                                            
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)             #: LOCAL Suffix = metadata attached to components (not sent to a solver).
        m.experiment_outputs.update([(m.y, float(self.row["y"]))])                #: Measured value for the output variable.
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)             
        m.unknown_parameters.update((k, pyo.value(k)) for k in [m.asymptote, m.rate])  #: Parameters to estimate.
                                                                                  
    def get_labeled_model(self):                                                  #: The method parmest calls.
        self.create_model(); self.label_model()                                   
        return self.model                                                         
                                                                                  
exp_list = [BODExperiment(data.loc[i]) for i in range(len(data))]                 #: Six experiment objects.
pest = parmest.Estimator(exp_list, obj_function="SSE")                            #: Estimator minimizing the sum of squared errors.
obj, theta = pest.theta_est()                                                     #: Solve the estimation NLP (Ipopt under the hood).
print(f"SSE = {obj:.3f}")                                                         
print(f"θ₁ (asymptote) = {theta['asymptote']:.4f},  θ₂ (rate) = {theta['rate']:.4f}")
                                                                                  
boot = pest.theta_est_bootstrap(200, seed=7)                                      #: 200 bootstrap re-estimations → DataFrame of θ samples.
ci = boot.quantile([0.025, 0.975])                                                #: Percentile 95% confidence intervals.
for k in ["asymptote", "rate"]:                                                   
    print(f"  95% CI {k:9s}: [{ci.loc[0.025, k]:.3f}, {ci.loc[0.975, k]:.3f}]")    
odd = ((boot["rate"] > 3) | (boot["asymptote"] < 0)).sum()                       #: Resamples with few distinct days can give absurd fits.
print(f"Degenerate bootstrap fits (rate > 3 or negative asymptote): {odd} of {len(boot)}")
print(f"Rank (Spearman) correlation θ₁–θ₂: {boot['asymptote'].corr(boot['rate'], method='spearman'):.2f}")  #: Rank correlation is robust to those outliers.
                                                                                  
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2))                              #: Fit and parameter cloud.
tt = np.linspace(0, 8, 100)                                                       
for _, r in boot.sample(40, random_state=1).iterrows():                           #: Thin grey curves: bootstrap fits.
    a1.plot(tt, r["asymptote"] * (1 - np.exp(-r["rate"] * tt)), color="#cfd8dc", lw=0.8)
a1.plot(tt, theta["asymptote"] * (1 - np.exp(-theta["rate"] * tt)), color="#ff2e7e", lw=2, label="best fit")
a1.scatter(data["hour"], data["y"], color="#06222e", zorder=3, label="data"); a1.legend(fontsize=8); a1.set_xlabel("day")
a2.scatter(boot["asymptote"], boot["rate"], s=8, color="#06222e", alpha=0.5)       
a2.set_xlim(boot["asymptote"].quantile([0.02, 0.98])); a2.set_ylim(boot["rate"].quantile([0.02, 0.98]))  #: Zoom on the central 96% of estimates.
a2.set_xlabel("θ₁ asymptote"); a2.set_ylabel("θ₂ rate"); a2.set_title("bootstrap estimates", fontsize=9)
fig.tight_layout(); fig.savefig("r05_parmest.png", dpi=110)                       
```

## Understanding the result
The point estimates reproduce the published values (θ₁ ≈ 19.14, θ₂ ≈ 0.531). The bootstrap shows how uncertain they are with only six points: the 95% interval for the rate spans a factor of four. Seven resamples (those that repeat the same few days) give absurd fits, a real hazard of bootstrapping tiny datasets. The rank correlation of **−0.74** shows the parameters trade off: a higher asymptote can be compensated by a slower rate. That is why joint confidence regions, not separate intervals, are reported in research. The same Experiment pattern scales to dynamic models (pyomo.dae) with many measured outputs, and parmest's scenario structure can feed directly into mpi-sppy for parallel estimation.

## Try it yourself
- Compute the parameter covariance with `pest.cov_est()` (it needs measurement-error information) and compare with the bootstrap spread.
- Leave out the day-3 point (a suspicious outlier) and see how the estimates move.

@@@ r06
title: Logic-Based Modeling: Strip Packing with Pyomo.GDP (Optimization & Engineering 2022)
concepts: four-term disjunctions, gdp.bigm vs gdp.hull, LP relaxation strength, model statistics, cloning models
summary: Pack rectangles into the shortest strip, comparing big-M and hull reformulations: the paper's central "systematic reformulation" idea.
paper: Chen, Q., Johnson, E. S., Bernal, D. E., Valentin, R., Kale, S., Bates, J., Siirola, J. D., & Grossmann, I. E. (2022). Pyomo.GDP: an ecosystem for logic based modeling and optimization development. Optimization and Engineering, 23, 607–642.
link: https://link.springer.com/10.1007/s11081-021-09601-7
@@@
## The paper
The paper argues that engineering optimization tools should provide **intuitive logical modeling**, **systematic computer-aided reformulations** and **flexible solution strategies**, and shows how Pyomo.GDP implements all three. Models are written with Disjuncts, Disjunctions and logical propositions. Transformations such as big-M and hull turn them into MILP/MINLP. Logic-based solvers (GDPopt) work on the disjunctive structure directly. A library of GDP benchmark models, including **strip packing**, is used to show the value of having multiple solution paths.

## Problem
Pack six rectangles into a strip of width **W = 10** so that the strip's **length L is minimal**. Rectangles cannot rotate or overlap. For every pair, one of four relations must hold: *i left of j*, *j left of i*, *i below j* or *j below i*. Formulate with GDP, then compare the **big-M** and **hull** reformulations: model size, LP relaxation bound, and time to optimality.

| Rectangle | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| width | 6 | 4 | 3 | 5 | 2 | 7 |
| length | 3 | 5 | 4 | 2 | 6 | 3 |

## Mathematical model
```model
minimize  L
s.t.      y_i + h_i ≤ L,   0 ≤ x_i ≤ W − w_i
          [x_i + w_i ≤ x_j] ∨ [x_j + w_j ≤ x_i] ∨ [y_i + h_i ≤ y_j] ∨ [y_j + h_j ≤ y_i]     ∀ i < j
```

## Code
```python
import itertools, time                                                             #: Pairs and timing.
import matplotlib.pyplot as plt                                                    #: Packing picture.
import matplotlib.patches as patches                                               
import pyomo.environ as pyo                                                        #: Pyomo core.
from pyomo.gdp import Disjunction                                                  #: GDP.
                                                                                   
w = [6, 4, 3, 5, 2, 7]; h = [3, 5, 4, 2, 6, 3]; W = 10                             #: Rectangle sizes and strip width.
R = range(len(w)); Lmax = sum(h)                                                   #: Upper bound on length: stack everything.
                                                                                   
m = pyo.ConcreteModel()                                                            #: Build the GDP model once.
m.x = pyo.Var(R, bounds=lambda m, i: (0, W - w[i]))                                #: Horizontal position (keeps the rectangle inside the strip).
m.y = pyo.Var(R, bounds=lambda m, i: (0, Lmax - h[i]))                             #: Vertical position.
m.L = pyo.Var(bounds=(max(h), Lmax))                                               #: Strip length to minimize.
m.obj = pyo.Objective(expr=m.L)                                                    
m.top = pyo.Constraint(R, rule=lambda m, i: m.y[i] + h[i] <= m.L)                  
                                                                                   
m.P = pyo.Set(initialize=list(itertools.combinations(R, 2)), dimen=2)              #: All 15 pairs.
m.no_overlap = Disjunction(m.P, rule=lambda m, i, j: [                             #: Shortcut syntax: a list of disjuncts, each a list of constraint expressions.
    [m.x[i] + w[i] <= m.x[j]],                                                     #: i left of j
    [m.x[j] + w[j] <= m.x[i]],                                                     #: j left of i
    [m.y[i] + h[i] <= m.y[j]],                                                     #: i below j
    [m.y[j] + h[j] <= m.y[i]],                                                     #: j below i
])                                                                                 
                                                                                   
solver = pyo.SolverFactory("highs")                                                
print(f"{'reformulation':14s} {'vars':>5s} {'cons':>5s} {'LP bound':>9s} {'MILP L':>7s} {'time s':>7s}")
for name in ["gdp.bigm", "gdp.hull"]:                                              #: Same GDP, two reformulations.
    mi = m.clone()                                                                 #: **clone()** deep-copies the model so transformations don't interfere.
    pyo.TransformationFactory(name).apply_to(mi)                                   #: Reformulate disjunctions into algebraic constraints + binaries.
    nv = sum(1 for _ in mi.component_data_objects(pyo.Var, active=True))           #: Count scalar variables...
    nc = sum(1 for _ in mi.component_data_objects(pyo.Constraint, active=True))    #: ...and constraints.
    relax = mi.clone()                                                             
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(relax)           #: LP relaxation: binaries become [0, 1].
    solver.solve(relax); lp = pyo.value(relax.obj)                                 
    t0 = time.time(); solver.solve(mi); dt = time.time() - t0                      
    print(f"{name:14s} {nv:5d} {nc:5d} {lp:9.2f} {pyo.value(mi.L):7.2f} {dt:7.2f}")
    sol = mi                                                                       
                                                                                   
area_bound = sum(wi * hi for wi, hi in zip(w, h)) / W                              #: A simple bound: total area / width.
print(f"Area lower bound: {area_bound:.2f}")                                       
fig, ax = plt.subplots(figsize=(4, 4.5))                                           #: Draw the optimal packing.
for i in R:                                                                        
    ax.add_patch(patches.Rectangle((pyo.value(sol.x[i]), pyo.value(sol.y[i])), w[i], h[i],
                                   facecolor=["#06222e", "#ff2e7e", "#9bb7c4", "#2a9d8f", "#e9a23b", "#7a8b99"][i], edgecolor="white", lw=2))
    ax.text(pyo.value(sol.x[i]) + w[i] / 2, pyo.value(sol.y[i]) + h[i] / 2, str(i), color="white", ha="center", va="center")
ax.set_xlim(0, W); ax.set_ylim(0, pyo.value(sol.L)); ax.set_aspect("equal"); ax.set_title(f"L = {pyo.value(sol.L):.0f}")
fig.tight_layout(); fig.savefig("r06_packing.png", dpi=110)                        
```

## Understanding the result
Both reformulations reach the same optimal length (L = 10), as they must. They differ in size and **relaxation strength**: the hull reformulation has 3.5× the variables and 4× the constraints (it disaggregates variables per disjunct), but its LP bound is tighter (6.12 vs 6.00). Both bounds are far below even the trivial area bound (9.3), a reminder of how weak LP relaxations of disjunctive models can be. On large instances that can mean far fewer branch-and-bound nodes. On small ones the bigger model may cost more than it saves. Being able to switch with one string is exactly the paper's point: **write the logic once, then experiment with reformulations and solvers**.

## Try it yourself
- Solve the GDP directly with a logic-based algorithm: `pyo.SolverFactory("gdpopt.loa").solve(m, mip_solver="highs", nlp_solver="ipopt")`.
- Allow 90° rotation by adding a Boolean choice per rectangle (a two-term disjunction swapping w and h).

@@@ r07
title: Stochastic Day-Ahead Bidding of a Wind Farm with Storage (Computers & Chemical Engineering 2022)
concepts: two-stage stochastic LP, scenario generation quality, fixing first-stage bids, re-optimizing recourse, perfect-information profit gap
summary: Bid wind energy into the day-ahead market under forecast uncertainty and evaluate how scenario quality and count affect real profits.
paper: Cramer, E., Paeleke, L., Mitsos, A., & Dahmen, M. (2022). Normalizing flow-based day-ahead wind power scenario generation for profitable and reliable delivery commitments by wind farm operators. Computers & Chemical Engineering, 166, 107923.
link: https://arxiv.org/abs/2204.02242
@@@
## The paper
The paper uses **normalizing flows** (a deep generative model) to generate day-ahead wind power scenarios **conditioned on wind-speed forecasts**, then feeds them into a two-stage **stochastic bidding problem** for a wind farm with a small battery. The model was implemented in **Pyomo 6.2** and solved with Gurobi. First stage: hourly day-ahead bids (≤ 100 MW). Second stage: storage operation (12.5 MW / 25 MWh, efficiency 0.91, returning to its initial charge) and shortfalls, penalized with factor ω = 1.5 times the absolute price. Profits are evaluated by fixing the bids, re-optimizing the second stage on real outcomes, and comparing to a perfect-foresight benchmark (the **perfect information profit gap**). Conditional scenarios clearly beat historical (unconditional) scenarios, even with only 3–5 scenarios.

## Problem
Reproduce the **analysis pipeline** on synthetic data (hourly instead of 15-minute steps; a simple conditional noise model stands in for the normalizing flow). For one day with a known forecast and prices, compare bids built from: (a) the point forecast only, (b) 10 *historical* unconditional scenarios, and (c) 3, 10 and 50 *conditional* scenarios. Evaluate each bid on 40 held-out realizations and report the average profit and the gap to perfect foresight.

## Mathematical model
```model
First stage:   0 ≤ Pᴰ_t ≤ 100                                    (bids, MW)
Scenario s:    Δ⁻_{s,t} ≥ Pᴰ_t − (W_{s,t} − Pin_{s,t} + Pout_{s,t}),  Δ⁻ ≥ 0     (shortfall; surplus can be curtailed)
               SOC_{s,t} = SOC_{s,t−1} + 0.91·Pin_{s,t} − Pout_{s,t}/0.91,   SOC_{s,24} = 12.5,  0 ≤ SOC ≤ 25,  0 ≤ Pin, Pout ≤ 12.5
maximize   Σ_t λ_t·Pᴰ_t − 1.5·Σ_t |λ_t|·Σ_s π_s·Δ⁻_{s,t}
```

## Code
```python
import numpy as np                                                                  #: Scenario generation and statistics.
import pandas as pd                                                                 #: Results table.
import pyomo.environ as pyo                                                         #: Pyomo.
                                                                                    
rng = np.random.default_rng(2019)                                                   #: Seeded.
T = 24; hrs = np.arange(T)                                                          
price = 45 + 18 * np.sin((hrs - 7) / 24 * 2 * np.pi) + rng.normal(0, 4, T)          #: Day-ahead prices (EUR/MWh), with a dip at night...
price[3] = -6.0                                                                     #: ...and one negative hour (why the penalty uses |λ|).
forecast = np.clip(0.55 + 0.25 * np.sin(hrs / 24 * 2 * np.pi + 1.0), 0, 1)          #: Forecast capacity factor for tomorrow.
                                                                                    
def conditional(n):                                                                 #: Stand-in for the conditional generative model: forecast + AR(1) error.
    e = np.zeros((n, T)); e[:, 0] = rng.normal(0, 0.12, n)                          
    for t in range(1, T):                                                           
        e[:, t] = 0.85 * e[:, t - 1] + rng.normal(0, 0.12 * np.sqrt(1 - 0.85**2), n)  #: Errors persist over hours, as real forecast errors do.
    return 100 * np.clip(forecast + e, 0, 1)                                        #: MW for a 100 MW farm.
def historical(n):                                                                  #: Unconditional scenarios: profiles from *other* days, ignoring tomorrow's forecast.
    shift = rng.uniform(0, 2 * np.pi, (n, 1)); level = rng.uniform(0.2, 0.8, (n, 1))
    return 100 * np.clip(level + 0.25 * np.sin(hrs / 24 * 2 * np.pi + shift) + rng.normal(0, 0.08, (n, T)), 0, 1)
                                                                                    
def wp(scenarios, bids=None):                                                       #: Wind-producer problem; with `bids` given it only re-optimizes storage.
    S = range(len(scenarios))                                                       
    m = pyo.ConcreteModel()                                                         
    m.P = pyo.Var(range(T), bounds=(0, 100))                                        #: Day-ahead bids.
    if bids is not None:                                                            
        for t in range(T):                                                          
            m.P[t].fix(float(bids[t]))                                              #: Evaluation mode: first stage fixed.
    m.pin = pyo.Var(S, range(T), bounds=(0, 12.5)); m.pout = pyo.Var(S, range(T), bounds=(0, 12.5))
    m.soc = pyo.Var(S, range(T), bounds=(0, 25)); m.short = pyo.Var(S, range(T), within=pyo.NonNegativeReals)
    m.socbal = pyo.Constraint(S, range(T), rule=lambda m, s, t:                     #: Storage balance (initial charge 12.5 MWh).
        m.soc[s, t] == (12.5 if t == 0 else m.soc[s, t - 1]) + 0.91 * m.pin[s, t] - m.pout[s, t] / 0.91)
    m.socend = pyo.Constraint(S, rule=lambda m, s: m.soc[s, T - 1] == 12.5)         #: Return to the initial charge.
    m.imb = pyo.Constraint(S, range(T), rule=lambda m, s, t:                        #: Shortfall ≥ bid − delivered power.
        m.short[s, t] >= m.P[t] - (float(scenarios[s][t]) - m.pin[s, t] + m.pout[s, t]))
    m.charge_ok = pyo.Constraint(S, range(T), rule=lambda m, s, t: m.pin[s, t] <= float(scenarios[s][t]))  #: Can only charge from wind.
    m.profit = pyo.Objective(sense=pyo.maximize, expr=sum(float(price[t]) * m.P[t] for t in range(T))
        - 1.5 * sum(abs(float(price[t])) * m.short[s, t] for s in S for t in range(T)) / len(S))
    pyo.SolverFactory("highs").solve(m)                                             
    return np.array([pyo.value(m.P[t]) for t in range(T)]), pyo.value(m.profit)     
                                                                                    
tests = conditional(40)                                                             #: Held-out "real" outcomes for evaluation.
perfect = np.mean([wp([w])[1] for w in tests])                                      #: Perfect-information profit (bid knowing the outcome).
methods = {"point forecast": [100 * forecast], "historical (10)": historical(10),   
           "conditional (3)": conditional(3), "conditional (10)": conditional(10), "conditional (50)": conditional(50)}
rows = []                                                                           
for name, scen in methods.items():                                                  
    bids, _ = wp(list(scen))                                                        #: 1) Stochastic bidding with this scenario set.
    actual = np.mean([wp([w], bids=bids)[1] for w in tests])                        #: 2) Fix bids, re-optimize storage on each real outcome.
    rows.append([name, round(bids.sum()), round(actual), f"{(actual - perfect) / perfect:+.1%}"])
print(f"Perfect-information profit (avg): {perfect:,.0f} EUR")                     
print(pd.DataFrame(rows, columns=["scenarios", "total bid MWh", "avg profit EUR", "gap to perfect"]).to_string(index=False))
```

## Understanding the result
**Historical** scenarios ignore tomorrow's forecast, so their bids are badly placed and profit falls about 25% short of perfect foresight. The headline result of the paper is reproduced: conditioning on the forecast matters most. Among conditional sets, **50 scenarios** do best. **3 scenarios** are noticeably worse because a tiny sample is noisy (the paper's normalizing flow was more stable at small sizes than other generators, but sampling noise never vanishes). In this synthetic setup the **point forecast** is surprisingly competitive, since our forecast errors are symmetric and the storage absorbs small shortfalls. With skewed real-world errors that advantage disappears, which is why evaluations must use realistic data. The evaluation protocol is the key research skill shown here: **fix first-stage decisions, re-optimize recourse on out-of-sample outcomes, compare to perfect information.**

## Try it yourself
- Increase the penalty factor ω to 3 and observe bids shrinking toward a lower quantile of the scenarios.
- Replace the AR(1) generator with a model you train on data (e.g., a Gaussian copula or a small generative network).

@@@ r08
title: Battery Arbitrage with Degradation Costs (Energy Storage 2024)
concepts: storage scheduling LP, degradation cost per throughput, sensitivity sweep, ex-post evaluation of "hidden" costs
summary: Schedule a battery against hourly prices, then measure how ignoring degradation inflates apparent profits.
paper: Schade, C., & Egging-Bratseth, R. (2024). Battery degradation: Impact on economic dispatch. Energy Storage, 6(2), e588.
link: https://onlinelibrary.wiley.com/doi/full/10.1002/est2.588
@@@
## The paper
The paper builds an **economic dispatch model for battery price arbitrage** with an accurate, scalable formulation of degradation that combines the effects of cycle depth and state of charge on calendar and cycle aging, implemented in **Pyomo** and solved with Gurobi. It shows that **ignoring degradation** produces schedules whose real profitability is overstated: costs only appear in *ex-post* calculations. It also runs a sensitivity analysis on battery replacement costs. Here we implement a simplified throughput-based version (degradation cost per MWh discharged) to reproduce the *analysis*: scheduling with and without degradation, ex-post accounting, and a replacement-cost sweep.

## Problem
A 1 MW / 2 MWh battery (charge and discharge efficiency 95%, usable state of charge 10–90%) trades a week of hourly day-ahead prices (synthetic, seeded). Degradation cost per MWh discharged = replacement cost (€/kWh) × 1000 / (cycle life 5,000 × depth 0.8). For replacement costs of **0–300 €/kWh**:

1. Schedule **with** degradation in the objective.
2. Schedule **ignoring** degradation, then charge the degradation **ex post**.

Compare net profits and equivalent full cycles.

## Mathematical model
```model
maximize   Σ_t λ_t·(dis_t − ch_t) − c_deg·Σ_t dis_t
s.t.       soc_t = soc_{t−1} + 0.95·ch_t − dis_t / 0.95,    0.2 ≤ soc_t ≤ 1.8 MWh
           0 ≤ ch_t, dis_t ≤ 1 MW,    soc_end = soc_start = 1.0
c_deg = R·1000 / (5000·0.8)   [€/MWh],   R = replacement cost in €/kWh
```

## Code
```python
import numpy as np                                                                #: Prices and arrays.
import pandas as pd                                                               #: Results table.
import matplotlib.pyplot as plt                                                   #: Sensitivity chart.
import pyomo.environ as pyo                                                       #: Pyomo.
                                                                                  
rng = np.random.default_rng(24)                                                   #: One synthetic week of hourly prices.
H = 24 * 7; hrs = np.arange(H)                                                    
daily = 60 + 25 * np.sin((hrs % 24 - 9) / 24 * 2 * np.pi) + 15 * np.sin((hrs % 24 - 15) / 12 * 2 * np.pi)  #: Two daily peaks.
price = daily + rng.normal(0, 8, H) + np.repeat(rng.normal(0, 10, 7), 24)         #: Hourly noise plus day-to-day level shifts.
                                                                                  
m = pyo.ConcreteModel()                                                           #: Build once, re-solve for every cost assumption.
m.T = pyo.RangeSet(0, H - 1)                                                      
m.cdeg = pyo.Param(mutable=True, initialize=0.0)                                  #: Degradation cost in the objective (€/MWh discharged).
m.ch = pyo.Var(m.T, bounds=(0, 1)); m.dis = pyo.Var(m.T, bounds=(0, 1))           #: Charge / discharge power (MW = MWh per hour).
m.soc = pyo.Var(m.T, bounds=(0.2, 1.8))                                           #: State of charge within 10–90% of 2 MWh.
m.bal = pyo.Constraint(m.T, rule=lambda m, t: m.soc[t] == (1.0 if t == 0 else m.soc[t - 1]) + 0.95 * m.ch[t] - m.dis[t] / 0.95)
m.end = pyo.Constraint(expr=m.soc[H - 1] == 1.0)                                  #: Finish where we started (no free energy).
m.revenue = pyo.Expression(expr=sum(float(price[t]) * (m.dis[t] - m.ch[t]) for t in m.T))  #: Market revenue.
m.throughput = pyo.Expression(expr=sum(m.dis[t] for t in m.T))                    #: MWh discharged.
m.obj = pyo.Objective(expr=m.revenue - m.cdeg * m.throughput, sense=pyo.maximize) 
solver = pyo.SolverFactory("highs")                                               
                                                                                  
def run(cdeg_model):                                                              #: Solve with a given degradation cost in the objective.
    m.cdeg = cdeg_model; solver.solve(m)                                          
    return pyo.value(m.revenue), pyo.value(m.throughput)                          
                                                                                  
rev0, thr0 = run(0.0)                                                             #: Degradation-blind schedule (computed once).
rows = []                                                                         
for R in [0, 50, 100, 150, 200, 300]:                                             #: Replacement cost sweep (€/kWh).
    c = R * 1000 / (5000 * 0.8)                                                   #: €/MWh discharged.
    rev, thr = run(c)                                                             #: Degradation-aware schedule.
    rows.append([R, round(c, 1), round(rev - c * thr), round(thr / 1.6, 1),       #: Equivalent full cycles = throughput / usable capacity (1.6 MWh).
                 round(rev0), round(rev0 - c * thr0), round(thr0 / 1.6, 1)])
df = pd.DataFrame(rows, columns=["R €/kWh", "c_deg €/MWh", "aware: net €", "aware: cycles",
                                 "blind: apparent €", "blind: true net €", "blind: cycles"])
print(df.to_string(index=False))                                                  
                                                                                  
fig, ax = plt.subplots(figsize=(6, 3.4))                                          #: Value of modeling degradation.
ax.plot(df["R €/kWh"], df["aware: net €"], "-o", color="#ff2e7e", label="degradation-aware schedule")
ax.plot(df["R €/kWh"], df["blind: true net €"], "-o", color="#06222e", label="blind schedule, true net")
ax.axhline(0, color="#999", lw=0.8); ax.set_xlabel("battery replacement cost (€/kWh)"); ax.set_ylabel("weekly net profit (€)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("r08_degradation.png", dpi=110)
```

## Understanding the result
The degradation-blind schedule cycles the battery hard. Its *apparent* revenue looks attractive, but once degradation is charged ex post its true net profit falls quickly and turns **negative** at realistic replacement costs. The degradation-aware schedule cycles less, skipping small price spreads that do not pay for the wear, and stays profitable. That is the paper's main message, reproduced with a simple throughput model. Their richer formulations (cycle depth, average state of charge) add binaries or piecewise-linear terms, but the analysis pipeline is identical: **mutable cost parameter → re-solve → ex-post evaluation table**.

## Try it yourself
- Add a cycle-depth effect: piecewise-linear cost of depth-of-discharge with `pyo.Piecewise` per day.
- Prevent simultaneous charging and discharging with a binary and test a week with negative prices.

@@@ r09
title: Day-Ahead Smart-Grid Dispatch with PV, Wind, Battery and V2G Electric Vehicles (Sensors 2021)
concepts: microgrid energy balance, EV availability windows, mode-exclusivity binaries, Bonmin (as in the paper), scenario comparison
summary: Minimize grid imports for a microgrid by scheduling a battery and vehicle-to-grid EVs around renewable output.
paper: Day Ahead Optimal Dispatch Schedule in a Smart Grid Containing Distributed Energy Resources and Electric Vehicles. Sensors, 21(21), 7295 (2021).
link: https://www.mdpi.com/1424-8220/21/21/7295
@@@
## The paper
The paper presents a **day-ahead optimal dispatch** for a smart grid with two-axis tracking PV panels, wind turbines, a battery energy storage system (BESS) and electric vehicles operating in **vehicle-to-grid (V2G)** mode as additional storage. The goal is to **minimize fuel-based energy imported from the main grid**. The optimizer is implemented in **Pyomo** and solved with the open-source **Bonmin** solver. We reproduce the structure with synthetic profiles and also use Bonmin.

## Problem
A microgrid over 24 hours has PV and wind generation, a building load, a **200 kWh / 50 kW battery**, and **three EVs** (60 kWh, 11 kW chargers) parked during known windows. Each EV must leave with **at least 80%** charge. Surplus renewable power can be curtailed; grid export earns nothing. Minimize total grid import, comparing **V2G enabled** (EVs may discharge) with **smart charging only**.

## Mathematical model
```model
minimize   Σ_t import_t
s.t.       PV_t + WT_t + import_t + bdis_t + Σ_e edis_{e,t} = load_t + bch_t + Σ_e ech_{e,t} + curtail_t
           battery:  bsoc_t = bsoc_{t−1} + 0.95·bch_t − bdis_t/0.95,   bch_t ≤ 50·ub_t,  bdis_t ≤ 50·(1 − ub_t)
           EV e:     esoc_{e,t} = esoc_{e,t−1} + 0.92·ech − edis/0.92,  ech, edis = 0 when not parked,
                     ech ≤ 11·ue,  edis ≤ 11·(1 − ue),  esoc_{e,departure} ≥ 0.8·60
```

## Code
```python
import numpy as np                                                                  #: Profiles.
import matplotlib.pyplot as plt                                                     #: Dispatch plot.
import pyomo.environ as pyo                                                         #: Pyomo.
                                                                                    
T = range(24); h = np.arange(24)                                                    
pv = np.clip(120 * np.sin((h - 6) / 13 * np.pi), 0, None)                           #: PV output (kW): daylight bell curve.
wt = 30 + 20 * np.cos(h / 24 * 2 * np.pi)                                           #: Wind output (kW): stronger at night.
load = 70 + 40 * np.exp(-((h - 19) ** 2) / 6) + 25 * np.exp(-((h - 8) ** 2) / 4)    #: Building load with morning and evening peaks.
EVS = {"EV1": dict(arr=8, dep=17, soc0=20), "EV2": dict(arr=9, dep=18, soc0=30),    #: Workplace EVs: arrival/departure hour, kWh on arrival.
       "EV3": dict(arr=18, dep=23, soc0=25)}                                        #: An evening visitor.
                                                                                    
def dispatch(v2g=True):                                                             
    m = pyo.ConcreteModel()                                                         
    m.T = pyo.Set(initialize=T, ordered=True); m.E = pyo.Set(initialize=EVS.keys())
    m.imp = pyo.Var(m.T, within=pyo.NonNegativeReals)                               #: Grid import.
    m.cur = pyo.Var(m.T, within=pyo.NonNegativeReals)                               #: Curtailed renewable power.
    m.bch = pyo.Var(m.T, bounds=(0, 50)); m.bdis = pyo.Var(m.T, bounds=(0, 50))     #: Battery power.
    m.bsoc = pyo.Var(m.T, bounds=(20, 200)); m.ub = pyo.Var(m.T, within=pyo.Binary) #: Battery energy and charge/discharge mode.
    m.ech = pyo.Var(m.E, m.T, bounds=(0, 11)); m.edis = pyo.Var(m.E, m.T, bounds=(0, 11))
    m.esoc = pyo.Var(m.E, m.T, bounds=(0, 60)); m.ue = pyo.Var(m.E, m.T, within=pyo.Binary)
    for e, d in EVS.items():                                                        #: EVs can only exchange power while parked.
        for t in T:                                                                 
            if not (d["arr"] <= t < d["dep"]):                                      
                m.ech[e, t].fix(0); m.edis[e, t].fix(0)                             
            if not v2g:                                                             
                m.edis[e, t].fix(0)                                                 #: Smart-charging scenario: no discharging.
    m.obj = pyo.Objective(expr=sum(m.imp[t] for t in m.T))                          #: Minimize imported energy.
    m.balance = pyo.Constraint(m.T, rule=lambda m, t:                               #: Power balance at the microgrid bus.
        float(pv[t] + wt[t]) + m.imp[t] + m.bdis[t] + sum(m.edis[e, t] for e in m.E)
        == float(load[t]) + m.bch[t] + sum(m.ech[e, t] for e in m.E) + m.cur[t])
    m.cur_lim = pyo.Constraint(m.T, rule=lambda m, t: m.cur[t] <= float(pv[t] + wt[t]))  #: Can curtail at most what is produced.
    m.bsoc_bal = pyo.Constraint(m.T, rule=lambda m, t:                              
        m.bsoc[t] == (100 if t == 0 else m.bsoc[t - 1]) + 0.95 * m.bch[t] - m.bdis[t] / 0.95)
    m.bend = pyo.Constraint(expr=m.bsoc[23] >= 100)                                 #: Leave the battery as full as we found it.
    m.bmode1 = pyo.Constraint(m.T, rule=lambda m, t: m.bch[t] <= 50 * m.ub[t])      #: Binary prevents simultaneous charge...
    m.bmode2 = pyo.Constraint(m.T, rule=lambda m, t: m.bdis[t] <= 50 * (1 - m.ub[t]))  #: ...and discharge.
    m.esoc_bal = pyo.Constraint(m.E, m.T, rule=lambda m, e, t:                      
        m.esoc[e, t] == (EVS[e]["soc0"] if t == 0 else m.esoc[e, t - 1]) + 0.92 * m.ech[e, t] - m.edis[e, t] / 0.92)
    m.emode1 = pyo.Constraint(m.E, m.T, rule=lambda m, e, t: m.ech[e, t] <= 11 * m.ue[e, t])
    m.emode2 = pyo.Constraint(m.E, m.T, rule=lambda m, e, t: m.edis[e, t] <= 11 * (1 - m.ue[e, t]))
    m.depart = pyo.Constraint(m.E, rule=lambda m, e: m.esoc[e, EVS[e]["dep"] - 1] >= 0.8 * 60)  #: Owner's requirement at departure.
    res = pyo.SolverFactory("bonmin").solve(m)                                      #: Bonmin, as in the paper (handles MILP and convex MINLP).
    return m, res                                                                   
                                                                                    
out = {}                                                                            
for label, flag in [("smart charging", False), ("V2G", True)]:                      
    mdl, res = dispatch(flag)                                                       
    out[label] = mdl                                                                
    imp = pyo.value(mdl.obj); cur = sum(pyo.value(mdl.cur[t]) for t in T)           
    evd = sum(pyo.value(mdl.edis[e, t]) for e in EVS for t in T)                    
    print(f"{label:15s} status={res.solver.termination_condition}  grid import={imp:6.1f} kWh  curtailed={cur:5.1f} kWh  EV→grid={evd:5.1f} kWh")
print(f"Renewables {pv.sum() + wt.sum():.0f} kWh vs load {load.sum():.0f} kWh + EV needs")
                                                                                    
mv = out["V2G"]                                                                     #: Plot the V2G dispatch.
fig, ax = plt.subplots(figsize=(7, 3.4))                                            
ax.plot(h, load, "k--", lw=1, label="load"); ax.fill_between(h, 0, pv + wt, color="#9bb7c4", alpha=0.6, label="PV + wind")
ax.bar(h, [pyo.value(mv.imp[t]) for t in T], color="#ff2e7e", label="grid import")
ax.plot(h, [sum(pyo.value(mv.ech[e, t]) - pyo.value(mv.edis[e, t]) for e in EVS) for t in T], color="#06222e", lw=2, label="EV net charging")
ax.set_xlabel("hour"); ax.set_ylabel("kW"); ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig("r09_microgrid.png", dpi=110)
```

## Understanding the result
Renewables exceed the load at midday and fall short in the evening peak. The battery shifts some midday surplus to the evening. With **V2G**, parked EVs act as extra storage: they charge from surplus and can discharge during the evening peak when they still meet their departure requirement. This lowers grid import compared with smart charging alone. Two modeling details carry over to any storage problem: **fixing variables outside availability windows** (cleaner than extra constraints) and **mode binaries** that forbid simultaneous charge and discharge, which matters whenever prices or penalties could make that physically meaningless trick profitable.

## Try it yourself
- Add a battery degradation cost (Example R8) and see how much V2G remains worthwhile.
- Make EV3 leave at 21:00 instead of 23:00 and check whether it can still reach 80%.

@@@ r10
title: From LLM-Generated Structured Formulations to Pyomo (SolverLLM, NeurIPS 2025)
concepts: building models programmatically from a spec, setattr on models, safe eval of expression strings, error-feedback retries, solution verification
summary: Turn a structured formulation, the kind an LLM produces, into a solved Pyomo model, with automatic error feedback and verification.
paper: Li, D., Zhao, X., Yu, L., Liu, Y., Cheng, W., Chen, Z., Chen, Z., Chen, F., Zhao, C., & Chen, H. (2025). SolverLLM: Leveraging Test-Time Scaling for Optimization Problem via LLM-Guided Search. arXiv:2510.16916 (NeurIPS 2025).
link: https://arxiv.org/abs/2510.16916
@@@
## The paper
SolverLLM is a training-free framework that uses **LLM-guided Monte Carlo Tree Search** to turn natural-language optimization problems into solver-ready **Pyomo** code. Each tree layer generates one element of the formulation: problem **type**, **sets**, **parameters**, **variables**, **objective** and **constraints**. Objective and constraint expressions are strings that reference components with a `model.` prefix. A complete formulation is converted to Pyomo code and executed. If execution fails, the error message is fed back into a regeneration prompt, with a bounded number of retries.

This example implements the **assembly and feedback machinery** around such an output. The "LLM" responses are written in the code (no API call), so the example runs offline and is reproducible. The indexed-constraint field `forall` is our own small extension for readability.

## Problem
Natural-language task: *"A bakery makes bread, cakes and pies. Profits are 3, 8 and 6 dollars per batch. Each batch uses oven hours (1, 2, 1.5) and labor hours (2, 3, 2.5); 80 oven hours and 130 labor hours are available. At least 10 batches of bread must be made. Maximize profit."*

A first candidate formulation (simulating an LLM mistake) refers to a parameter that does not exist. The builder must catch the error, produce **feedback text**, accept a corrected candidate, solve it, and **verify** the solution against every constraint.

## Mathematical model
```model
Spec (JSON-like):  type, sets[], parameters[], variables[], objective{sense, expression}, constraints[{name, expression, forall?}]
Builder:           Set/Param/Var created with setattr(model, name, ...)
                   expressions evaluated in a restricted namespace {model, sum, index variables}
Loop:              build → solve → on error: feedback(error) → next candidate (max 3 tries) → verify
```

## Code
```python
import pyomo.environ as pyo                                                         #: Pyomo.
                                                                                    
candidate_1 = {                                                                     #: "LLM output" #1: structured formulation with a bug.
    "type": "LP",                                                                   
    "sets": [{"name": "P", "elements": ["bread", "cake", "pie"]},                   
             {"name": "R", "elements": ["oven", "labor"]}],                         
    "parameters": [                                                                 
        {"name": "profit", "index_set": "P", "values": {"bread": 3, "cake": 8, "pie": 6}},
        {"name": "use", "index_set": ["R", "P"], "values": [["oven", "bread", 1], ["oven", "cake", 2], ["oven", "pie", 1.5],
                                                           ["labor", "bread", 2], ["labor", "cake", 3], ["labor", "pie", 2.5]]},
        {"name": "avail", "index_set": "R", "values": {"oven": 80, "labor": 130}}],
    "variables": [{"name": "x", "index_set": "P", "domain": "NonNegativeReals", "description": "batches"}],
    "objective": {"sense": "maximize", "expression": "sum(model.profit[p] * model.x[p] for p in model.P)"},
    "constraints": [                                                                
        {"name": "capacity", "forall": {"r": "R"}, "expression": "sum(model.use[r, p] * model.x[p] for p in model.P) <= model.cap[r]"},  #: Bug: `model.cap` was never defined (the parameter is called `avail`).
        {"name": "min_bread", "expression": "model.x['bread'] >= 10"}]}             
candidate_2 = {**candidate_1, "constraints": [                                      #: "LLM output" #2: same spec, repaired after feedback.
        {"name": "capacity", "forall": {"r": "R"}, "expression": "sum(model.use[r, p] * model.x[p] for p in model.P) <= model.avail[r]"},
        {"name": "min_bread", "expression": "model.x['bread'] >= 10"}]}             
                                                                                    
SAFE = {"__builtins__": {}, "sum": sum, "exp": pyo.exp, "log": pyo.log, "sqrt": pyo.sqrt}  #: Restricted namespace: no imports, no file access. (Still sandbox real LLM code!)
                                                                                    
def build(spec):                                                                    #: Spec → Pyomo ConcreteModel.
    m = pyo.ConcreteModel(name=spec["type"])                                        
    for s in spec["sets"]:                                                          
        setattr(m, s["name"], pyo.Set(initialize=s["elements"]))                    #: **setattr** adds a component under a name chosen at run time.
    for p in spec["parameters"]:                                                    
        idx = p.get("index_set")                                                    
        if idx is None:                                                             
            setattr(m, p["name"], pyo.Param(initialize=p["value"]))                 
        elif isinstance(idx, list):                                                 #: Multi-index: JSON cannot have tuple keys, so values arrive as rows [i, j, value].
            sets = [getattr(m, n) for n in idx]                                     #: **getattr** fetches a component by its name string.
            setattr(m, p["name"], pyo.Param(*sets, initialize={tuple(r[:-1]): r[-1] for r in p["values"]}))
        else:                                                                       
            setattr(m, p["name"], pyo.Param(getattr(m, idx), initialize=p["values"]))
    for v in spec["variables"]:                                                     
        dom = getattr(pyo, v["domain"])                                             #: "NonNegativeReals" → pyo.NonNegativeReals.
        args = [getattr(m, v["index_set"])] if v.get("index_set") else []           
        setattr(m, v["name"], pyo.Var(*args, within=dom))                           
    o = spec["objective"]                                                           
    m.obj = pyo.Objective(expr=eval(o["expression"], {**SAFE, "model": m}),          #: Evaluate the string. Names go in the *globals* dict: generator expressions inside eval cannot see a locals dict.
                          sense=pyo.maximize if o["sense"] == "maximize" else pyo.minimize)
    for c in spec["constraints"]:                                                   
        if "forall" in c:                                                           #: Indexed constraint: one copy per element of the set.
            (var, set_name), = c["forall"].items()                                  
            rule = lambda mm, i, c=c, var=var: eval(c["expression"], {**SAFE, "model": mm, var: i})  #: Bind `model` and the index name (e.g. r). Default args freeze loop values.
            setattr(m, c["name"], pyo.Constraint(getattr(m, set_name), rule=rule))  
        else:                                                                       
            setattr(m, c["name"], pyo.Constraint(expr=eval(c["expression"], {**SAFE, "model": m})))
    return m                                                                        
                                                                                    
def verify(m, tol=1e-6):                                                            #: Independent check: every constraint satisfied at the reported solution?
    bad = []                                                                        
    for con in m.component_data_objects(pyo.Constraint, active=True):               
        body = pyo.value(con.body)                                                  
        if (con.has_lb() and body < pyo.value(con.lower) - tol) or (con.has_ub() and body > pyo.value(con.upper) + tol):
            bad.append(con.name)                                                    
    return bad                                                                      
                                                                                    
llm_outputs = iter([candidate_1, candidate_2])                                      #: Stand-in for successive LLM calls.
feedback = None                                                                     
for attempt in range(1, 4):                                                         #: Bounded retries, as in the paper's regeneration loop.
    spec = next(llm_outputs)                                                        #: In a real system: call the LLM here with the task + `feedback`.
    try:                                                                            
        model = build(spec)                                                         
        res = pyo.SolverFactory("highs").solve(model)                               
        pyo.assert_optimal_termination(res)                                         #: Raises an error unless the solver proved optimality.
    except Exception as err:                                                        #: Any failure becomes feedback text for the next generation.
        feedback = f"Attempt {attempt} failed with {type(err).__name__}: {err}"     
        print(feedback.splitlines()[0][:110])                                       
        continue                                                                    
    print(f"Attempt {attempt}: built and solved. Profit = {pyo.value(model.obj):.2f}")
    print("  plan:", {p: round(pyo.value(model.x[p]), 2) for p in model.P})         
    print("  constraint check:", verify(model) or "all satisfied")                  
    print("  components:", [c.name for c in model.component_objects(descend_into=False)])  #: List what the builder created.
    break                                                                           
```

## Understanding the result
The first candidate fails while the model is built: `model.cap` does not exist. Pyomo logs which constraint rule failed and for which index (`oven`), and the exception message is exactly the kind of feedback SolverLLM passes back to the LLM. The repaired candidate builds, solves to optimality and passes an **independent verification**. Pyomo features that make LLM-to-solver pipelines practical: `setattr`/`getattr` to create components from names, expressions as Python objects that can be evaluated from strings, `component_data_objects` for generic checks, and `assert_optimal_termination` for clean failure signals.

**Safety note:** `eval` on model-generated strings is risky even with an empty `__builtins__`. In production, parse expressions into an AST and allow only whitelisted node types, or run generated code in an isolated sandbox.

## Try it yourself
- Add a third candidate that builds fine but is **infeasible** (e.g., `min_bread ≥ 100`) and make the feedback report the termination condition.
- Replace `eval` with a safe parser using Python's `ast` module that only allows names, numbers, arithmetic, comparisons, `sum` and generator expressions.
