
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"

temperature_file = TABLES / "Temperature_LOOCV_optimizer_test.csv"
pressure_file = TABLES / "Pressure_LOOCV_maxls50.csv"

temperature_log_file = TABLES / "Temperature_optimizer_log.csv"
pressure_log_file = TABLES / "Pressure_maxls50_optimizer_log.csv"

temperature_warnings_file = TABLES / "Temperature_optimizer_warnings.csv"
pressure_warnings_file = TABLES / "Pressure_maxls50_warnings.csv"

# --------------------------------------------------
# Load data
# --------------------------------------------------

temp = pd.read_csv(temperature_file)
press = pd.read_csv(pressure_file)

temp_log = pd.read_csv(temperature_log_file)
press_log = pd.read_csv(pressure_log_file)

def read_warnings(path):
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

temp_warnings = read_warnings(temperature_warnings_file)
press_warnings = read_warnings(pressure_warnings_file)

# --------------------------------------------------
# Validation metrics
# --------------------------------------------------

def calculate_metrics(data, actual_col, predicted_col):
    actual = data[actual_col].astype(float)
    predicted = data[predicted_col].astype(float)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }

temp_metrics = calculate_metrics(
    temp,
    "Actual_Temperature_K",
    "Predicted_Temperature_K"
)

press_metrics = calculate_metrics(
    press,
    "Actual_Pressure_Pa",
    "Predicted_Pressure_Pa"
)

# --------------------------------------------------
# Optimizer diagnostics
# --------------------------------------------------

def optimizer_statistics(log):
    total = len(log)
    successful = int((log["Warnflag"] == 0).sum())
    unsuccessful = total - successful

    return {
        "Total": total,
        "Successful": successful,
        "Unsuccessful": unsuccessful,
        "Success_Rate_Percent": (
            100 * successful / total if total else np.nan
        )
    }

temp_stats = optimizer_statistics(temp_log)
press_stats = optimizer_statistics(press_log)

# --------------------------------------------------
# Summary table
# --------------------------------------------------

summary = pd.DataFrame([
    {
        "Model": "Temperature GPR",
        "Samples": len(temp),
        "MAE": temp_metrics["MAE"],
        "RMSE": temp_metrics["RMSE"],
        "R2": temp_metrics["R2"],
        "Total_Optimizer_Runs": temp_stats["Total"],
        "Successful_Runs": temp_stats["Successful"],
        "Unsuccessful_Runs": temp_stats["Unsuccessful"],
        "Success_Rate_Percent": temp_stats["Success_Rate_Percent"],
        "Scikit_Learn_Warnings": len(temp_warnings),
        "Diagnostic_MaxLS": 20
    },
    {
        "Model": "Pressure GPR",
        "Samples": len(press),
        "MAE": press_metrics["MAE"],
        "RMSE": press_metrics["RMSE"],
        "R2": press_metrics["R2"],
        "Total_Optimizer_Runs": press_stats["Total"],
        "Successful_Runs": press_stats["Successful"],
        "Unsuccessful_Runs": press_stats["Unsuccessful"],
        "Success_Rate_Percent": press_stats["Success_Rate_Percent"],
        "Scikit_Learn_Warnings": len(press_warnings),
        "Diagnostic_MaxLS": 50
    }
])

summary.to_csv(
    TABLES / "Optimizer_Diagnostics_Summary.csv",
    index=False
)

# --------------------------------------------------
# Collect optimizer failures
# --------------------------------------------------

failures = []

for model_name, log in [
    ("Temperature GPR", temp_log),
    ("Pressure GPR", press_log)
]:
    for _, row in log.iterrows():
        if int(row["Warnflag"]) != 0:

            run_number = int(row["Optimizer_Run"])

            if model_name == "Temperature GPR":
                fold = int(row["Fold"])
                held_out_u = float(row["Held_out_U"])
            else:
                # Pressure log does not directly store Fold or U.
                # Reconstruct them from the sequential run order.
                fold = ((run_number - 1) // 11) + 1
                held_out_u = float(
                    press.loc[
                        press["Fold"] == fold,
                        "U_inlet_m_s"
                    ].iloc[0]
                )

            failures.append({
                "Model": model_name,
                "Optimizer_Run": run_number,
                "Fold": fold,
                "Held_out_U_m_s": held_out_u,
                "Warnflag": int(row["Warnflag"]),
                "Task": row["Task"],
                "Function_Evaluations": row["Function_Evaluations"],
                "Iterations": row["Iterations"],
                "Objective_Function": row["Objective_Function"]
            })

failure_columns = [
    "Model", "Optimizer_Run", "Fold", "Held_out_U_m_s",
    "Warnflag", "Task", "Function_Evaluations",
    "Iterations", "Objective_Function"
]

pd.DataFrame(
    failures,
    columns=failure_columns
).to_csv(
    TABLES / "Optimizer_Failures.csv",
    index=False
)

# --------------------------------------------------
# Collect warnings
# --------------------------------------------------

warning_records = []

for model_name, warning_data in [
    ("Temperature GPR", temp_warnings),
    ("Pressure GPR", press_warnings)
]:
    for _, row in warning_data.iterrows():
        warning_records.append({
            "Model": model_name,
            "Fold": row.get("Fold", np.nan),
            "Held_out_U_m_s": row.get("Held_out_U", np.nan),
            "Warning": row.get("Warning", "")
        })

pd.DataFrame(
    warning_records,
    columns=["Model", "Fold", "Held_out_U_m_s", "Warning"]
).to_csv(
    TABLES / "Optimizer_Warnings.csv",
    index=False
)

# --------------------------------------------------
# Text report
# --------------------------------------------------

report = f"""
GPR OPTIMIZER DIAGNOSTICS REPORT
================================

1. DATASET AND MODEL STRUCTURE

The diagnostic analysis uses 19 OpenFOAM simulation cases.

Two independent single-output Gaussian Process Regression
(GPR) models were evaluated:

- Temperature objective (K)
- Pressure drop objective (Pa)

Leave-One-Out Cross-Validation (LOOCV) was used.

2. VALIDATION RESULTS

Temperature GPR:
MAE  = {temp_metrics['MAE']:.10e} K
RMSE = {temp_metrics['RMSE']:.10e} K
R2   = {temp_metrics['R2']:.10f}

Pressure GPR:
MAE  = {press_metrics['MAE']:.10e} Pa
RMSE = {press_metrics['RMSE']:.10e} Pa
R2   = {press_metrics['R2']:.10f}

3. OPTIMIZER DIAGNOSTICS

Temperature diagnostic:
- Custom L-BFGS-B optimizer
- maxls = 20
- Total optimizer runs: {temp_stats['Total']}
- Successful runs (Warnflag 0): {temp_stats['Successful']}
- Unsuccessful runs: {temp_stats['Unsuccessful']}
- Scikit-learn warnings: {len(temp_warnings)}

Pressure diagnostic:
- Custom L-BFGS-B optimizer
- maxls = 50
- Total optimizer runs: {press_stats['Total']}
- Successful runs (Warnflag 0): {press_stats['Successful']}
- Unsuccessful runs: {press_stats['Unsuccessful']}
- Scikit-learn warnings: {len(press_warnings)}

Each LOOCV fold includes one initial optimizer run and
10 additional restarts, giving 11 runs per fold.

4. INTERPRETATION AND LIMITATIONS

The custom optimizer diagnostics are additional experiments.
The original main GPR script used the default scikit-learn
optimizer rather than these custom optimizer configurations.

Temperature and pressure diagnostics used different maxls
settings (20 and 50, respectively). Therefore, their optimizer
statistics should not be interpreted as a fully controlled
comparison.

The pressure maxls=20 versus maxls=50 comparison on Fold 7
did not change the prediction, final kernel, or number of
unsuccessful restarts. The unsuccessful restart required
more function evaluations with maxls=50.

A zero scikit-learn warning count does not necessarily mean
that every individual SciPy optimizer run was successful.

The pressure optimizer log does not directly record Fold
and held-out velocity. These fields were reconstructed from
the sequential run order, assuming 11 runs per fold.

The 19-case dataset is relatively small. LOOCV results
represent internal validation and do not establish
generalization to unseen geometries or operating regimes.

These results evaluate surrogate-model predictions.
They do not independently validate a new physical optimum
through additional OpenFOAM simulations.

5. MAIN MODEL WARNING CONTEXT

The original main GPR run recorded:
- Two temperature lower-bound noise warnings
  in folds 8 and 9.
- Four pressure L-BFGS abnormal termination warnings
  in folds 9, 10, and 18.

These original-run warnings are distinct from the custom
optimizer diagnostic warning counts reported above.

6. UNCERTAINTY INTERVAL NOTE

The main model's return_std=True predictions include the
WhiteKernel noise contribution. Therefore, the plotted
uncertainty intervals should not be interpreted solely
as latent-function uncertainty.

================================
END OF REPORT
"""

with open(
    TABLES / "Optimizer_Diagnostics_Report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

print("Optimizer diagnostics report created successfully.")
print(summary.to_string(index=False))
print(f"\nFailures recorded: {len(failures)}")
print(f"Warnings recorded: {len(warning_records)}")
