# Multi-Objective Optimization of a Conjugate Heat Transfer (CHT) System

## Overview

This project develops a surrogate-assisted optimization framework for a Conjugate Heat Transfer (CHT) system using Gaussian Process Regression (GPR), Genetic Algorithms, NSGA-II, Pareto analysis, and TOPSIS.

The primary objective is to investigate the trade-off between the average regional temperature and pressure drop as a function of inlet velocity.

The workflow combines CFD simulation results with machine-learning-based surrogate models to explore the design space and identify trade-offs between competing engineering objectives.

## Research Objectives

The main objectives are:

- Analyze the relationship between inlet velocity and thermal performance.
- Develop Gaussian Process Regression (GPR) surrogate models for temperature and pressure drop.
- Evaluate surrogate prediction performance using Leave-One-Out Cross-Validation (LOOCV).
- Identify Pareto-optimal solutions using actual CFD results.
- Perform surrogate-assisted multi-objective optimization using NSGA-II.
- Compare the predicted Pareto front with the Pareto front obtained from CFD simulations.
- Apply TOPSIS to support engineering decision-making under different objective preferences.
- Quantify the engineering trade-off between temperature reduction and pressure-drop increase.

## Repository Structure

```text
CHT_Optimization/
│
├── data/
│   ├── master_results_2.csv
│   └── outputs-gpt.csv
│
├── results/
│   ├── figures/
│   └── tables/
│
├── scripts/
│   ├── 01_data_inspection.py
│   ├── 02_objective_calculation.py
│   ├── 03_objective_plot.py
│   ├── 04_gpr_model.py
│   ├── 05_gpr_validation.py
│   ├── 06_validation_plot.py
│   ├── 07_gpr_objective_analysis.py
│   ├── 08_genetic_algorithm.py
│   ├── 09_pareto_analysis.py
│   ├── 10_multiobjective_gpr.py
│   ├── 11_nsga2_optimization.py
│   ├── 12_pareto_comparison.py
│   ├── 13_quantitative_comparison.py
│   ├── 14_topsis_decision.py
│   ├── 15_topsis_sensitivity.py
│   ├── 16_engineering_tradeoff.py
│   ├── 17_final_results_consolidation.py
│   ├── 18_optimizer_diagnostics_report.py
│   ├── compare_pressure_maxls.py
│   ├── pressure_optimizer_test.py
│   ├── temperature_optimizer_test.py
│   └── project_paths.py
│
├── .gitignore
├── requirements.txt
└── README.md

## Dataset

The repository contains two datasets:

### 1. Extended CFD Dataset

File: `data/master_results_2.csv`

- Contains 19 CFD simulation cases.
- Used as the primary dataset for the extended multi-objective optimization workflow.
- Includes inlet velocity, regional temperature measurements, and pressure-drop information.

### 2. Initial CFD Dataset

File: `data/outputs-gpt.csv`

- Contains 15 CFD simulation cases.
- Used in the initial single-objective analysis and optimization workflow.
- Represents an earlier stage of the project.

The two datasets correspond to different stages of the analysis and should not be treated as interchangeable.

### Objective Definition

The thermal objective is defined as:

\[
T_{\mathrm{objective}} =
\frac{T_{\mathrm{left}} + T_{\mathrm{right}}}{2}
\]

where:

- \(T_{\mathrm{left}}\) is the average temperature of the left region.
- \(T_{\mathrm{right}}\) is the average temperature of the right region.

The second optimization objective is pressure drop (\(\Delta P\)).

Both objectives are treated as minimization objectives.

## Methodology

The project is organized into the following stages:

### Stage 1: Initial Data Analysis and Single-Objective Optimization

Scripts: `01`–`08`

- Inspect and preprocess the initial CFD dataset.
- Calculate the thermal objective.
- Develop and evaluate an initial GPR model.
- Apply a Genetic Algorithm (GA) for single-objective optimization.

### Stage 2: CFD-Based Pareto Analysis

Script: `09_pareto_analysis.py`

- Evaluate the 19 CFD cases in the extended dataset.
- Identify non-dominated solutions based on temperature and pressure drop.
- Establish the CFD-based Pareto front as a reference for subsequent analysis.

### Stage 3: Multi-Objective Surrogate Modeling

Script: `10_multiobjective_gpr.py`

- Develop separate Gaussian Process Regression models for temperature and pressure drop.
- Evaluate both models using Leave-One-Out Cross-Validation (LOOCV).
- Use fold-wise preprocessing to avoid data leakage during validation.

### Stage 4: Surrogate-Assisted NSGA-II Optimization

Script: `11_nsga2_optimization.py`

- Apply NSGA-II to the two trained surrogate models.
- Minimize predicted temperature and pressure drop simultaneously.
- Search within the inlet velocity range of 0.05–0.40 m/s.
- Generate a surrogate-predicted Pareto front.

### Stage 5: Pareto Front Comparison

Scripts: `12_pareto_comparison.py` and `13_quantitative_comparison.py`

- Compare the surrogate-predicted Pareto solutions with the CFD-based Pareto front.
- Quantify the distance between predicted solutions and the available CFD Pareto points.

### Stage 6: Multi-Criteria Decision-Making

Scripts: `14_topsis_decision.py` and `15_topsis_sensitivity.py`

- Apply TOPSIS to rank the surrogate-predicted Pareto solutions.
- Investigate the effect of different temperature and pressure-drop weights.
- Examine how engineering preferences influence the selected operating condition.

### Stage 7: Engineering Trade-Off Analysis

Script: `16_engineering_tradeoff.py`

- Quantify temperature reduction and pressure-drop increase across the operating range.
- Evaluate the engineering trade-off between thermal performance and hydraulic resistance.

### Stage 8: Final Results and Diagnostics

Scripts: `17_final_results_consolidation.py` and `18_optimizer_diagnostics_report.py`

- Consolidate the final optimization and validation results.
- Generate summary tables and diagnostic reports.
- Examine optimizer convergence, warnings, and failed optimization runs.


## Validation Results

The extended multi-objective GPR models were evaluated using Leave-One-Out Cross-Validation (LOOCV) on the 19 available CFD cases.

| Metric | Temperature Model | Pressure Model |
|---|---:|---:|
| MAE | 0.00024525 K | 0.00003576 Pa |
| RMSE | 0.00053653 K | 0.00010671 Pa |
| R² | 0.995395 | 0.999922 |

These results indicate strong predictive performance on the available dataset. However, the limited number of CFD samples should be considered when interpreting model accuracy and generalization.

## Key Optimization Results

- The extended CFD dataset contains 19 simulation cases.
- The CFD-based Pareto analysis identified 12 non-dominated solutions.
- NSGA-II generated 100 surrogate-predicted Pareto solutions.
- The surrogate optimization explored the inlet velocity range of 0.05–0.40 m/s.

The engineering trade-off between the two objectives is illustrated by the approximate endpoint values:

| Inlet Velocity (m/s) | Temperature (K) | Pressure Drop (Pa) |
|---:|---:|---:|
| 0.05 | 311.465065 | 0.004510 |
| 0.40 | 311.444846 | 0.043241 |

Increasing inlet velocity reduces the predicted temperature by approximately 0.0202 K, while pressure drop increases substantially.

These values illustrate the competing objectives and should be interpreted as surrogate-based results rather than independently validated new CFD simulations.


## Limitations

The following limitations should be considered:

- The extended dataset contains only 19 CFD simulation cases.
- NSGA-II optimization is performed using GPR surrogate predictions; the generated solutions are not 100 additional CFD simulations.
- The surrogate-predicted Pareto front has not yet been independently validated through new OpenFOAM simulations.
- The nearest-neighbor distance comparison with the CFD Pareto front is a geometric comparison, not an independent measure of predictive accuracy.
- The TOPSIS ranking depends on the selected objective weights and normalization procedure.
- The current repository contains processed CFD results and Python analysis scripts, but not the complete OpenFOAM case setup, geometry, or mesh files.

## Reproducibility

The optimization scripts use Python and the project dependencies listed in `requirements.txt`.

To install the dependencies:

```bash
pip install -r requirements.txt
```
Run the scripts from the project root directory. The `project_paths.py` module defines project-relative paths for accessing data and saving results.

The main extended workflow is organized in numerical order:

1. `09_pareto_analysis.py`
2. `10_multiobjective_gpr.py`
3. `11_nsga2_optimization.py`
4. `12_pareto_comparison.py`
5. `13_quantitative_comparison.py`
6. `14_topsis_decision.py`
7. `15_topsis_sensitivity.py`
8. `16_engineering_tradeoff.py`
9. `17_final_results_consolidation.py`

Scripts `18_optimizer_diagnostics_report.py`, `pressure_optimizer_test.py`, and `temperature_optimizer_test.py` provide supplementary diagnostic analyses.

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- SciPy
- Scikit-learn
- pymoo (NSGA-II)
- Gaussian Process Regression
- Genetic Algorithms
- TOPSIS
- OpenFOAM (CFD data source)

## Author

**Maedeh Poursheikhali**

Mechanical Engineering

