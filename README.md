# The Pyomo Companion

![The Pyomo Companion by Mahir Absar Khan](assets/social-preview.png)

**Optimization modeling in Python, from first model to research code**

by **Mahir Absar Khan**

*The Pyomo Companion* is a practical handbook for learning and using [Pyomo](https://www.pyomo.org/), the open-source optimization modeling language for Python. It starts from the basic ideas of optimization, explains every important Pyomo construct in plain language, and then puts them to work in forty complete, tested programs, with an explanation for every line of code.

## Read the book

**Read online:** https://mahir-606.github.io/The_Pyomo_Companion_By_Mahir_Absar_Khan/

| Edition | File | Notes |
|---|---|---|
| PDF | [`book/The-Pyomo-Companion.pdf`](book/The-Pyomo-Companion.pdf) | 246 A4 pages, clickable contents, bookmarks |
| Web (read online) | **[https://mahir-606.github.io/The_Pyomo_Companion_By_Mahir_Absar_Khan/](https://mahir-606.github.io/The_Pyomo_Companion_By_Mahir_Absar_Khan/)** | Search, copy-code buttons, explanations beside each line; source in [`docs/index.html`](docs/index.html) |

## What is inside

- **Part I: Foundations.** Optimization concepts in plain language, installing Pyomo and solvers, and the anatomy of a model.
- **Part II: The Pyomo Language.** A syntax reference for models, sets, parameters, variables, expressions, objectives, constraints, solvers, results and duals, data input, modeling techniques, GDP, `pyomo.dae`, units, transformations, debugging and research workflow.
- **Part III–V: 30 worked examples** (10 easy, 10 medium, 10 hard), from a first linear program to vehicle routing, unit commitment, stochastic and robust optimization, optimal control and Benders decomposition.
- **Part VI: 10 research examples**, simplified re-implementations of models from recent papers in machine learning, operations research and energy systems.
- **Appendices:** cheat sheet, complete syntax reference list, error messages and fixes, solver guide, glossary, references and a syntax index.

## Run the examples

Every example is a standalone script in [`examples/`](examples). The problem statement and mathematical model sit at the top of each file, and every line of code is explained in a comment above it. The output each script should print is in its folder's `expected_output/`.

```bash
pip install -r requirements.txt          # Pyomo, HiGHS and the scientific Python stack
python examples/01_easy/E01_the_furniture_workshop.py
```

HiGHS (installed above) solves all linear and mixed-integer examples. Nonlinear and mixed-integer nonlinear examples also need **Ipopt**, **Bonmin** and **Couenne**. Two easy ways to get them:

```bash
# option 1: conda-forge
conda install -c conda-forge ipopt coin-or-bonmin coin-or-couenne

# option 2: IDAES binary distribution (any OS), then add ~/.idaes/bin to your PATH
pip install idaes-pse
idaes get-extensions
```

Example R04 also needs `mpi-sppy` (included in `requirements.txt`).

### Easy

| # | Example |
|---|---|
| E01 | [The Furniture Workshop: Your First Linear Program](examples/01_easy/E01_the_furniture_workshop.py) |
| E02 | [The Diet Problem: Sets, Parameters and Rules](examples/01_easy/E02_the_diet_problem.py) |
| E03 | [The Transportation Problem: Two-Dimensional Indexing](examples/01_easy/E03_the_transportation_problem.py) |
| E04 | [The Assignment Problem: Binary Variables](examples/01_easy/E04_the_assignment_problem.py) |
| E05 | [The 0-1 Knapsack: Choosing a Subset](examples/01_easy/E05_the_0_1_knapsack.py) |
| E06 | [Blending: Ratio Constraints Made Linear](examples/01_easy/E06_blending.py) |
| E07 | [Designing a Can: Your First Nonlinear Program](examples/01_easy/E07_designing_a_can.py) |
| E08 | [Staff Shift Scheduling: Integer Variables and Wrap-Around Indexing](examples/01_easy/E08_staff_shift_scheduling.py) |
| E09 | [Production and Inventory over Time: Linking Periods](examples/01_easy/E09_production_and_inventory_over_time.py) |
| E10 | [Shadow Prices: What Is One More Hour Worth?](examples/01_easy/E10_shadow_prices.py) |

### Medium

| # | Example |
|---|---|
| M01 | [Capacitated Facility Location: Fixed Costs and Linking Constraints](examples/02_medium/M01_capacitated_facility_location.py) |
| M02 | [Markowitz Portfolio and the Efficient Frontier](examples/02_medium/M02_markowitz_portfolio_and_the_efficient_frontier.py) |
| M03 | [Nurse Rostering: A Healthcare Scheduling MILP](examples/02_medium/M03_nurse_rostering.py) |
| M04 | [Lot Sizing with Setup Costs: The Big-M Switch](examples/02_medium/M04_lot_sizing_with_setup_costs.py) |
| M05 | [Minimum-Cost Network Flow: Sets of Arcs](examples/02_medium/M05_minimum_cost_network_flow.py) |
| M06 | [Regression as Optimization: Least Squares vs Least Absolute Deviations](examples/02_medium/M06_regression_as_optimization.py) |
| M07 | [Bin Packing: Minimizing Containers with Symmetry Breaking](examples/02_medium/M07_bin_packing.py) |
| M08 | [Single-Machine Scheduling with Disjunctive Big-M Constraints](examples/02_medium/M08_single_machine_scheduling_with_disjunctive_big.py) |
| M09 | [Piecewise-Linear Costs: Quantity Discounts with Piecewise](examples/02_medium/M09_piecewise_linear_costs.py) |
| M10 | [Two-Echelon Supply Chain from pandas DataFrames](examples/02_medium/M10_two_echelon_supply_chain_from_pandas.py) |

### Hard

| # | Example |
|---|---|
| H01 | [The Traveling Salesperson Problem with MTZ Subtour Elimination](examples/03_hard/H01_the_traveling_salesperson_problem_with_mtz.py) |
| H02 | [Capacitated Vehicle Routing (CVRP) with Load-Based MTZ Constraints](examples/03_hard/H02_capacitated_vehicle_routing_cvrp_with_load.py) |
| H03 | [Unit Commitment: Scheduling Power Plants Hour by Hour](examples/03_hard/H03_unit_commitment.py) |
| H04 | [Two-Stage Stochastic Capacity Planning with Scenario Blocks](examples/03_hard/H04_two_stage_stochastic_capacity_planning_with.py) |
| H05 | [Job-Shop Scheduling with Generalized Disjunctive Programming (GDP)](examples/03_hard/H05_job_shop_scheduling_with_generalized_disjunctive.py) |
| H06 | [Operating-Room Surgery Scheduling: A Healthcare MILP](examples/03_hard/H06_operating_room_surgery_scheduling.py) |
| H07 | [Optimal Epidemic Control with pyomo.dae](examples/03_hard/H07_optimal_epidemic_control_with_pyomo_dae.py) |
| H08 | [Robust Production Planning (Bertsimas–Sim Budget of Uncertainty)](examples/03_hard/H08_robust_production_planning_bertsimas_sim_budget.py) |
| H09 | [The Pooling Problem: Local vs Global Optimization (Haverly)](examples/03_hard/H09_the_pooling_problem.py) |
| H10 | [Benders Decomposition for Facility Location](examples/03_hard/H10_benders_decomposition_for_facility_location.py) |

### Research

| # | Example | Based on |
|---|---|---|
| R01 | [Optimizing over a Trained Neural Network](examples/04_research/R01_optimizing_over_a_trained_neural_network.py) | [OMLT, JMLR 2022](https://jmlr.org/papers/v23/22-0277.html) |
| R02 | [Mixed-Integer Optimization with Constraint Learning](examples/04_research/R02_mixed_integer_optimization_with_constraint_learning.py) | [OptiCL, Operations Research 2025](https://arxiv.org/abs/2111.04469) |
| R03 | [Predict-then-Optimize with SPO+](examples/04_research/R03_predict_then_optimize_with_spo.py) | [PyEPO, Math. Programming Computation 2024](https://arxiv.org/abs/2206.14234) |
| R04 | [Two-Stage Stochastic Programming with mpi-sppy](examples/04_research/R04_two_stage_stochastic_programming_with_mpi.py) | [mpi-sppy, Math. Programming Computation 2023](https://github.com/Pyomo/mpi-sppy) |
| R05 | [Parameter Estimation with Uncertainty using parmest (Pyomo contrib)](examples/04_research/R05_parameter_estimation_with_uncertainty_using_parmest.py) | [parmest, FOCAPD 2019](https://www.osti.gov/servlets/purl/1761797) |
| R06 | [Logic-Based Modeling: Strip Packing with Pyomo.GDP](examples/04_research/R06_logic_based_modeling.py) | [Optimization & Engineering 2022](https://link.springer.com/10.1007/s11081-021-09601-7) |
| R07 | [Stochastic Day-Ahead Bidding of a Wind Farm with Storage](examples/04_research/R07_stochastic_day_ahead_bidding_of_a.py) | [Computers & Chemical Engineering 2022](https://arxiv.org/abs/2204.02242) |
| R08 | [Battery Arbitrage with Degradation Costs](examples/04_research/R08_battery_arbitrage_with_degradation_costs.py) | [Energy Storage 2024](https://onlinelibrary.wiley.com/doi/full/10.1002/est2.588) |
| R09 | [Day-Ahead Smart-Grid Dispatch with PV, Wind, Battery and V2G Electric Vehicles](examples/04_research/R09_day_ahead_smart_grid_dispatch_with.py) | [Sensors 2021](https://www.mdpi.com/1424-8220/21/21/7295) |
| R10 | [From LLM-Generated Structured Formulations to Pyomo](examples/04_research/R10_from_llm_generated_structured_formulations_to.py) | [SolverLLM, NeurIPS 2025](https://arxiv.org/abs/2510.16916) |

The research examples are simplified re-implementations written for teaching, using synthetic data. They are not the original authors' code. Please cite the original papers when you build on their methods (full references are in Appendix F of the book).

## Rebuild the book

The complete source (chapters in Markdown, annotated examples and the build scripts) is in [`source/`](source). See [`source/README.md`](source/README.md).

## License

- **Code** (the example programs in `examples/` and the build scripts in `source/`): [MIT License](LICENSE).
- **Book text and design** (the PDF and HTML editions and the chapter text): © 2026 Mahir Absar Khan, all rights reserved. See [LICENSE-BOOK.md](LICENSE-BOOK.md).

Pyomo is developed by the Pyomo team and released under the BSD license. This book is an independent work and is not affiliated with or endorsed by the Pyomo project.

## Citation

If this book helps your work, please cite it:

```bibtex
@book{khan2026pyomocompanion,
  author    = {Khan, Mahir Absar},
  title     = {The Pyomo Companion: Optimization Modeling in Python, from First Model to Research Code},
  year      = {2026},
  url       = {https://github.com/Mahir-606/The_Pyomo_Companion_By_Mahir_Absar_Khan}
}
```

## About the author

Mahir Absar Khan is an industrial and production engineer and a Research Assistant at the Computational Intelligence and Operations Laboratory. He researches machine learning and LLMs in supply chains, manufacturing, and healthcare, and has co-authored papers at ACM, ICML, IJCAI, and AAAI venues.
