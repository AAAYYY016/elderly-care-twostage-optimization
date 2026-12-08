# Two-Stage Sequential Optimization for Community-Embedded Elderly-Care Facilities

Reproducible Python implementation for the manuscript *"A two-stage sequential optimization framework for spatial configuration and differentiated service pricing of community-embedded elderly-care facilities"*.

## Repository Structure

| Script | Description | Corresponding Manuscript Outputs |
| :--- | :--- | :--- |
| `fig3_distance_network.py` | Inter-community spatial distance matrix analysis and circular chord visualization | Fig 3 |
| `fig4_station_allocation.py` | Distance-positioned bipartite network visualization of optimal station allocation | Fig 4 |
| `stage1_abd_nsga2.py` | Stage 1 discrete facility location-allocation and scale optimization via ABD-NSGA-II | Fig 4 metrics |
| `stage1_budget_repair_experiments.py` | Single-step budget-repair comparison (Exp 1A, 500 samples) and 2x4 initialization-repair ablation under strict 10,000-FE budget (Exp 1B-2, 25 seeds) | Fig 5, Fig 6, Table 3 |
| `stage1_nsga2_benchmark.py` | Full-convergence head-to-head benchmark of standard NSGA-II vs. ABD-NSGA-II (`POP_SIZE=100`, `MAX_ITER=300`, 25 paired seeds) | Table 4 |
| `stage2_im_apga.py` | Stage 2 continuous differentiated service pricing optimization via IM-APGA | Table 2 |
| `stage2_penalty_sensitivity.py` | Constraint-violation convergence and initial-penalty sensitivity analysis across four orders of magnitude (`lambda_0` in {0.05, 0.2, 1, 10, 500}) | Fig 7, Fig 8 |
| `stage2_mechanism_ablation.py` | 2x2 factorial ablation study of unidirectional ring migration and adaptive penalty regulation (`MAX_ITER=250`, 25 paired seeds) | Fig 9, Fig 10, Table 5 |

## Requirements

- Python 3.11+ (tested on Python 3.11.3)
- NumPy (`2.3.2`), Pandas (`2.3.1`), SciPy (`1.16.1`), Matplotlib (`3.10.3`)

```bash
pip install numpy pandas scipy matplotlib
```

## Usage

Place all scripts in the same directory and run any script directly:

```bash
python fig3_distance_network.py
python fig4_station_allocation.py
python stage1_abd_nsga2.py
python stage1_budget_repair_experiments.py
python stage1_nsga2_benchmark.py
python stage2_im_apga.py
python stage2_penalty_sensitivity.py
python stage2_mechanism_ablation.py
```
