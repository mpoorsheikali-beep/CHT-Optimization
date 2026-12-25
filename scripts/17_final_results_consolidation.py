
import numpy as np
import pandas as pd

from project_paths import DATA_DIR, TABLES_DIR


# --------------------------------------------------
# 1. Load final datasets
# --------------------------------------------------

openfoam = pd.read_csv(DATA_DIR / "master_results_2.csv")
pareto = pd.read_csv(TABLES_DIR / "pareto_results.csv")
nsga2 = pd.read_csv(TABLES_DIR / "NSGA2_pareto_results.csv")
loocv = pd.read_csv(TABLES_DIR / "LOOCV_pointwise_errors.csv")
topsis = pd.read_csv(TABLES_DIR / "TOPSIS_sensitivity_results.csv")



# --------------------------------------------------
# 2. Prepare OpenFOAM master dataset
# --------------------------------------------------

openfoam["T_objective_K"] = (
    openfoam["T_left_avg_75s_K"]
    + openfoam["T_right_avg_75s_K"]
) / 2

pareto_velocities = pareto["U_inlet_m_s"].values

openfoam["Is_Pareto_Optimal"] = openfoam[
    "U_inlet_m_s"
].apply(
    lambda u: np.any(
        np.isclose(pareto_velocities, u, atol=1e-8, rtol=0)
    )
)

openfoam.to_csv(
    TABLES_DIR / "Final_OpenFOAM_Results.csv",
    index=False
)


# --------------------------------------------------
# 3. GPR validation metrics
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    r2 = 1 - (
        np.sum(errors ** 2)
        / np.sum((actual - np.mean(actual)) ** 2)
    )

    return mae, rmse, r2


T_mae, T_rmse, T_r2 = calculate_metrics(
    loocv["T_actual_K"].values,
    loocv["T_predicted_K"].values
)

P_mae, P_rmse, P_r2 = calculate_metrics(
    loocv["P_actual_Pa"].values,
    loocv["P_predicted_Pa"].values
)

validation = pd.DataFrame({
    "Objective": ["Temperature", "Pressure Drop"],
    "MAE": [T_mae, P_mae],
    "RMSE": [T_rmse, P_rmse],
    "R2": [T_r2, P_r2],
    "Validation_Points": [len(loocv), len(loocv)]
})

validation.to_csv(
    TABLES_DIR / "Final_GPR_Validation.csv",
    index=False
)


# --------------------------------------------------
# 4. TOPSIS best solutions
# --------------------------------------------------

scenarios = {
    "Temperature_70_Pressure_30":
        "Temperature_70_Pressure_30_Score",

    "Equal_Weights_50_50":
        "Equal_Weights_50_50_Score",

    "Temperature_30_Pressure_70":
        "Temperature_30_Pressure_70_Score"
}

topsis_summary = []

for scenario, score_column in scenarios.items():

    best = topsis.loc[
        topsis[score_column].idxmax()
    ]

    topsis_summary.append({
        "Scenario": scenario,
        "Velocity_m_s": best["U_inlet_m_s"],
        "Temperature_K": best["T_objective_K"],
        "Pressure_Drop_Pa": best["Pressure_drop_Pa"],
        "TOPSIS_Score": best[score_column]
    })

pd.DataFrame(topsis_summary).to_csv(
    TABLES_DIR / "Final_TOPSIS_Summary.csv",
    index=False
)


# --------------------------------------------------
# 5. Optimization summary
# --------------------------------------------------

summary = pd.DataFrame({

    "Parameter": [
        "OpenFOAM simulations",
        "OpenFOAM Pareto solutions",
        "NSGA-II Pareto solutions",
        "GPR validation points",
        "Minimum velocity (m/s)",
        "Maximum velocity (m/s)",
        "Minimum temperature (K)",
        "Maximum temperature (K)",
        "Minimum pressure drop (Pa)",
        "Maximum pressure drop (Pa)"
    ],

    "Value": [
        len(openfoam),
        len(pareto),
        len(nsga2),
        len(loocv),
        openfoam["U_inlet_m_s"].min(),
        openfoam["U_inlet_m_s"].max(),
        openfoam["T_objective_K"].min(),
        openfoam["T_objective_K"].max(),
        openfoam["Pressure_drop_Pa"].min(),
        openfoam["Pressure_drop_Pa"].max()
    ]
})

summary.to_csv(
    TABLES_DIR / "Final_Optimization_Summary.csv",
    index=False
)


# --------------------------------------------------
# 6. Print final report
# --------------------------------------------------

print("\n========== FINAL PROJECT SUMMARY ==========")

print("\nOpenFOAM simulations:", len(openfoam))
print("OpenFOAM Pareto solutions:", len(pareto))
print("NSGA-II Pareto solutions:", len(nsga2))
print("GPR validation points:", len(loocv))

print("\n========== GPR VALIDATION ==========")

print(validation.to_string(index=False))

print("\n========== TOPSIS RESULTS ==========")

print(pd.DataFrame(topsis_summary).to_string(index=False))

print("\n========== OUTPUT FILES ==========")

print("1. Final_OpenFOAM_Results.csv")
print("2. Final_GPR_Validation.csv")
print("3. Final_TOPSIS_Summary.csv")
print("4. Final_Optimization_Summary.csv")

print("\nFinal consolidation completed successfully.")
