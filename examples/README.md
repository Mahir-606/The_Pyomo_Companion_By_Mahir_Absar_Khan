# Examples

Forty standalone Pyomo programs from *The Pyomo Companion*. Each file starts with the problem statement and the mathematical model, and every line of code is explained in a comment above it. `expected_output/` in each folder holds the output the script printed when the book was built (timings and floating-point digits may differ slightly on your machine).

## Easy

| # | Example |
|---|---|
| E01 | [The Furniture Workshop: Your First Linear Program](01_easy/E01_the_furniture_workshop.py) |
| E02 | [The Diet Problem: Sets, Parameters and Rules](01_easy/E02_the_diet_problem.py) |
| E03 | [The Transportation Problem: Two-Dimensional Indexing](01_easy/E03_the_transportation_problem.py) |
| E04 | [The Assignment Problem: Binary Variables](01_easy/E04_the_assignment_problem.py) |
| E05 | [The 0-1 Knapsack: Choosing a Subset](01_easy/E05_the_0_1_knapsack.py) |
| E06 | [Blending: Ratio Constraints Made Linear](01_easy/E06_blending.py) |
| E07 | [Designing a Can: Your First Nonlinear Program](01_easy/E07_designing_a_can.py) |
| E08 | [Staff Shift Scheduling: Integer Variables and Wrap-Around Indexing](01_easy/E08_staff_shift_scheduling.py) |
| E09 | [Production and Inventory over Time: Linking Periods](01_easy/E09_production_and_inventory_over_time.py) |
| E10 | [Shadow Prices: What Is One More Hour Worth?](01_easy/E10_shadow_prices.py) |

## Medium

| # | Example |
|---|---|
| M01 | [Capacitated Facility Location: Fixed Costs and Linking Constraints](02_medium/M01_capacitated_facility_location.py) |
| M02 | [Markowitz Portfolio and the Efficient Frontier](02_medium/M02_markowitz_portfolio_and_the_efficient_frontier.py) |
| M03 | [Nurse Rostering: A Healthcare Scheduling MILP](02_medium/M03_nurse_rostering.py) |
| M04 | [Lot Sizing with Setup Costs: The Big-M Switch](02_medium/M04_lot_sizing_with_setup_costs.py) |
| M05 | [Minimum-Cost Network Flow: Sets of Arcs](02_medium/M05_minimum_cost_network_flow.py) |
| M06 | [Regression as Optimization: Least Squares vs Least Absolute Deviations](02_medium/M06_regression_as_optimization.py) |
| M07 | [Bin Packing: Minimizing Containers with Symmetry Breaking](02_medium/M07_bin_packing.py) |
| M08 | [Single-Machine Scheduling with Disjunctive Big-M Constraints](02_medium/M08_single_machine_scheduling_with_disjunctive_big.py) |
| M09 | [Piecewise-Linear Costs: Quantity Discounts with Piecewise](02_medium/M09_piecewise_linear_costs.py) |
| M10 | [Two-Echelon Supply Chain from pandas DataFrames](02_medium/M10_two_echelon_supply_chain_from_pandas.py) |

## Hard

| # | Example |
|---|---|
| H01 | [The Traveling Salesperson Problem with MTZ Subtour Elimination](03_hard/H01_the_traveling_salesperson_problem_with_mtz.py) |
| H02 | [Capacitated Vehicle Routing (CVRP) with Load-Based MTZ Constraints](03_hard/H02_capacitated_vehicle_routing_cvrp_with_load.py) |
| H03 | [Unit Commitment: Scheduling Power Plants Hour by Hour](03_hard/H03_unit_commitment.py) |
| H04 | [Two-Stage Stochastic Capacity Planning with Scenario Blocks](03_hard/H04_two_stage_stochastic_capacity_planning_with.py) |
| H05 | [Job-Shop Scheduling with Generalized Disjunctive Programming (GDP)](03_hard/H05_job_shop_scheduling_with_generalized_disjunctive.py) |
| H06 | [Operating-Room Surgery Scheduling: A Healthcare MILP](03_hard/H06_operating_room_surgery_scheduling.py) |
| H07 | [Optimal Epidemic Control with pyomo.dae](03_hard/H07_optimal_epidemic_control_with_pyomo_dae.py) |
| H08 | [Robust Production Planning (Bertsimas–Sim Budget of Uncertainty)](03_hard/H08_robust_production_planning_bertsimas_sim_budget.py) |
| H09 | [The Pooling Problem: Local vs Global Optimization (Haverly)](03_hard/H09_the_pooling_problem.py) |
| H10 | [Benders Decomposition for Facility Location](03_hard/H10_benders_decomposition_for_facility_location.py) |

## Research

| # | Example | Based on |
|---|---|---|
| R01 | [Optimizing over a Trained Neural Network](04_research/R01_optimizing_over_a_trained_neural_network.py) | [OMLT, JMLR 2022](https://jmlr.org/papers/v23/22-0277.html) |
| R02 | [Mixed-Integer Optimization with Constraint Learning](04_research/R02_mixed_integer_optimization_with_constraint_learning.py) | [OptiCL, Operations Research 2025](https://arxiv.org/abs/2111.04469) |
| R03 | [Predict-then-Optimize with SPO+](04_research/R03_predict_then_optimize_with_spo.py) | [PyEPO, Math. Programming Computation 2024](https://arxiv.org/abs/2206.14234) |
| R04 | [Two-Stage Stochastic Programming with mpi-sppy](04_research/R04_two_stage_stochastic_programming_with_mpi.py) | [mpi-sppy, Math. Programming Computation 2023](https://github.com/Pyomo/mpi-sppy) |
| R05 | [Parameter Estimation with Uncertainty using parmest (Pyomo contrib)](04_research/R05_parameter_estimation_with_uncertainty_using_parmest.py) | [parmest, FOCAPD 2019](https://www.osti.gov/servlets/purl/1761797) |
| R06 | [Logic-Based Modeling: Strip Packing with Pyomo.GDP](04_research/R06_logic_based_modeling.py) | [Optimization & Engineering 2022](https://link.springer.com/10.1007/s11081-021-09601-7) |
| R07 | [Stochastic Day-Ahead Bidding of a Wind Farm with Storage](04_research/R07_stochastic_day_ahead_bidding_of_a.py) | [Computers & Chemical Engineering 2022](https://arxiv.org/abs/2204.02242) |
| R08 | [Battery Arbitrage with Degradation Costs](04_research/R08_battery_arbitrage_with_degradation_costs.py) | [Energy Storage 2024](https://onlinelibrary.wiley.com/doi/full/10.1002/est2.588) |
| R09 | [Day-Ahead Smart-Grid Dispatch with PV, Wind, Battery and V2G Electric Vehicles](04_research/R09_day_ahead_smart_grid_dispatch_with.py) | [Sensors 2021](https://www.mdpi.com/1424-8220/21/21/7295) |
| R10 | [From LLM-Generated Structured Formulations to Pyomo](04_research/R10_from_llm_generated_structured_formulations_to.py) | [SolverLLM, NeurIPS 2025](https://arxiv.org/abs/2510.16916) |

