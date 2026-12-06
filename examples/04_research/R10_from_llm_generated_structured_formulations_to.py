"""
The Pyomo Companion, Example R10 (Research)
From LLM-Generated Structured Formulations to Pyomo (SolverLLM, NeurIPS 2025)

Turn a structured formulation, the kind an LLM produces, into a solved Pyomo model, with
automatic error feedback and verification.

Based on:
  Li, D., Zhao, X., Yu, L., Liu, Y., Cheng, W., Chen, Z., Chen, Z., Chen, F., Zhao, C.,
  & Chen, H. (2025). SolverLLM: Leveraging Test-Time Scaling for Optimization Problem
  via LLM-Guided Search. arXiv:2510.16916 (NeurIPS 2025).
  https://arxiv.org/abs/2510.16916
  This is a simplified re-implementation for teaching, using synthetic data.

PROBLEM

Natural-language task: *"A bakery makes bread, cakes and pies. Profits are 3, 8 and 6 dollars per batch. Each batch uses oven hours (1, 2, 1.5) and labor hours (2, 3, 2.5); 80 oven hours and 130 labor hours are available. At least 10 batches of bread must be made. Maximize profit."*

A first candidate formulation (simulating an LLM mistake) refers to a parameter that does not exist. The builder must catch the error, produce feedback text, accept a corrected candidate, solve it, and verify the solution against every constraint.

MODEL

    Spec (JSON-like):  type, sets[], parameters[], variables[], objective{sense, expression}, constraints[{name, expression, forall?}]
    Builder:           Set/Param/Var created with setattr(model, name, ...)
                       expressions evaluated in a restricted namespace {model, sum, index variables}
    Loop:              build → solve → on error: feedback(error) → next candidate (max 3 tries) → verify

Concepts: building models programmatically from a spec, setattr on models, safe eval of expression strings, error-feedback retries, solution verification
Solvers:  highs

Author: Mahir Absar Khan
"""
# Pyomo.
import pyomo.environ as pyo

# "LLM output" #1: structured formulation with a bug.
candidate_1 = {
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
        # Bug: `model.cap` was never defined (the parameter is called `avail`).
        {"name": "capacity", "forall": {"r": "R"}, "expression": "sum(model.use[r, p] * model.x[p] for p in model.P) <= model.cap[r]"},
        {"name": "min_bread", "expression": "model.x['bread'] >= 10"}]}
# "LLM output" #2: same spec, repaired after feedback.
candidate_2 = {**candidate_1, "constraints": [
        {"name": "capacity", "forall": {"r": "R"}, "expression": "sum(model.use[r, p] * model.x[p] for p in model.P) <= model.avail[r]"},
        {"name": "min_bread", "expression": "model.x['bread'] >= 10"}]}

# Restricted namespace: no imports, no file access. (Still sandbox real LLM code!)
SAFE = {"__builtins__": {}, "sum": sum, "exp": pyo.exp, "log": pyo.log, "sqrt": pyo.sqrt}

# Spec → Pyomo ConcreteModel.
def build(spec):
    m = pyo.ConcreteModel(name=spec["type"])
    for s in spec["sets"]:
        # setattr adds a component under a name chosen at run time.
        setattr(m, s["name"], pyo.Set(initialize=s["elements"]))
    for p in spec["parameters"]:
        idx = p.get("index_set")
        if idx is None:
            setattr(m, p["name"], pyo.Param(initialize=p["value"]))
        # Multi-index: JSON cannot have tuple keys, so values arrive as rows [i, j, value].
        elif isinstance(idx, list):
            # getattr fetches a component by its name string.
            sets = [getattr(m, n) for n in idx]
            setattr(m, p["name"], pyo.Param(*sets, initialize={tuple(r[:-1]): r[-1] for r in p["values"]}))
        else:
            setattr(m, p["name"], pyo.Param(getattr(m, idx), initialize=p["values"]))
    for v in spec["variables"]:
        # "NonNegativeReals" → pyo.NonNegativeReals.
        dom = getattr(pyo, v["domain"])
        args = [getattr(m, v["index_set"])] if v.get("index_set") else []
        setattr(m, v["name"], pyo.Var(*args, within=dom))
    o = spec["objective"]
    # Evaluate the string. Names go in the *globals* dict: generator expressions inside eval
    # cannot see a locals dict.
    m.obj = pyo.Objective(expr=eval(o["expression"], {**SAFE, "model": m}),
                          sense=pyo.maximize if o["sense"] == "maximize" else pyo.minimize)
    for c in spec["constraints"]:
        # Indexed constraint: one copy per element of the set.
        if "forall" in c:
            (var, set_name), = c["forall"].items()
            # Bind `model` and the index name (e.g. r). Default args freeze loop values.
            rule = lambda mm, i, c=c, var=var: eval(c["expression"], {**SAFE, "model": mm, var: i})
            setattr(m, c["name"], pyo.Constraint(getattr(m, set_name), rule=rule))
        else:
            setattr(m, c["name"], pyo.Constraint(expr=eval(c["expression"], {**SAFE, "model": m})))
    return m

# Independent check: every constraint satisfied at the reported solution?
def verify(m, tol=1e-6):
    bad = []
    for con in m.component_data_objects(pyo.Constraint, active=True):
        body = pyo.value(con.body)
        if (con.has_lb() and body < pyo.value(con.lower) - tol) or (con.has_ub() and body > pyo.value(con.upper) + tol):
            bad.append(con.name)
    return bad

# Stand-in for successive LLM calls.
llm_outputs = iter([candidate_1, candidate_2])
feedback = None
# Bounded retries, as in the paper's regeneration loop.
for attempt in range(1, 4):
    # In a real system: call the LLM here with the task + `feedback`.
    spec = next(llm_outputs)
    try:
        model = build(spec)
        res = pyo.SolverFactory("highs").solve(model)
        # Raises an error unless the solver proved optimality.
        pyo.assert_optimal_termination(res)
    # Any failure becomes feedback text for the next generation.
    except Exception as err:
        feedback = f"Attempt {attempt} failed with {type(err).__name__}: {err}"
        print(feedback.splitlines()[0][:110])
        continue
    print(f"Attempt {attempt}: built and solved. Profit = {pyo.value(model.obj):.2f}")
    print("  plan:", {p: round(pyo.value(model.x[p]), 2) for p in model.P})
    print("  constraint check:", verify(model) or "all satisfied")
    # List what the builder created.
    print("  components:", [c.name for c in model.component_objects(descend_into=False)])
    break
