
import warnings
import numpy as np
import pandas as pd

from scipy.optimize import fmin_l_bfgs_b
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    WhiteKernel
)
from sklearn.preprocessing import MinMaxScaler
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from project_paths import DATA_DIR, TABLES_DIR


# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

df = pd.read_csv(DATA_DIR / "master_results_2.csv")

X = df[["U_inlet_m_s"]].values
y = df["Pressure_drop_Pa"].values

n = len(X)


# --------------------------------------------------
# 2. Define kernel
# --------------------------------------------------

def create_kernel():

    return (
        ConstantKernel(1.0, (1e-3, 1e3))
        * RBF(
            length_scale=0.1,
            length_scale_bounds=(1e-3, 1e2)
        )
        + WhiteKernel(
            noise_level=1e-6,
            noise_level_bounds=(1e-10, 1e-2)
        )
    )


# --------------------------------------------------
# 3. Define optimizer with increased maxls
# --------------------------------------------------


optimizer_log = []

def custom_optimizer(obj_func, initial_theta, bounds):

    theta_opt, func_min, info = fmin_l_bfgs_b(
        obj_func,
        initial_theta,
        bounds=bounds,
        maxls=50
    )

    optimizer_log.append({
        "Warnflag": info["warnflag"],
        "Task": info["task"],
        "Function_Evaluations": info["funcalls"],
        "Iterations": info["nit"],
        "Objective_Function": func_min
    })

    return theta_opt, func_min


# --------------------------------------------------
# 4. LOOCV with fold-wise scaling
# --------------------------------------------------

results = []
warning_log = []

for i in range(n):

    train_mask = np.arange(n) != i

    X_train = X[train_mask]
    X_test = X[~train_mask]

    y_train = y[train_mask]
    y_test = y[~train_mask]

    scaler = MinMaxScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = GaussianProcessRegressor(
        kernel=create_kernel(),
        optimizer=custom_optimizer,
        n_restarts_optimizer=10,
        normalize_y=True,
        random_state=42
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        model.fit(X_train_scaled, y_train)

    for warning in caught:
        warning_log.append({
            "Fold": i + 1,
            "Held_out_U": X_test[0, 0],
            "Warning": str(warning.message)
        })

    prediction = model.predict(X_test_scaled)[0]

    results.append({
        "Fold": i + 1,
        "U_inlet_m_s": X_test[0, 0],
        "Actual_Pressure_Pa": y_test[0],
        "Predicted_Pressure_Pa": prediction,
        "Absolute_Error_Pa": abs(y_test[0] - prediction),
        "Kernel": str(model.kernel_)
    })


# --------------------------------------------------
# 5. Calculate validation metrics
# --------------------------------------------------

results_df = pd.DataFrame(results)

mae = mean_absolute_error(
    results_df["Actual_Pressure_Pa"],
    results_df["Predicted_Pressure_Pa"]
)

rmse = np.sqrt(mean_squared_error(
    results_df["Actual_Pressure_Pa"],
    results_df["Predicted_Pressure_Pa"]
))

r2 = r2_score(
    results_df["Actual_Pressure_Pa"],
    results_df["Predicted_Pressure_Pa"]
)


# --------------------------------------------------
# 6. Save results
# --------------------------------------------------

results_df.to_csv(
    TABLES_DIR / "Pressure_LOOCV_maxls50.csv",
    index=False
)

pd.DataFrame(warning_log).to_csv(
    TABLES_DIR / "Pressure_maxls50_warnings.csv",
    index=False
)

optimizer_df = pd.DataFrame(optimizer_log)

optimizer_df.insert(
    0,
    "Optimizer_Run",
    range(1, len(optimizer_df) + 1)
)

optimizer_df.to_csv(
    TABLES_DIR / "Pressure_maxls50_optimizer_log.csv",
    index=False
)

print("\n--- Optimizer Convergence Summary ---")
print(optimizer_df["Warnflag"].value_counts().sort_index().to_string())

print("\nTotal optimizer runs:", len(optimizer_df))
print("Successful runs:", (optimizer_df["Warnflag"] == 0).sum())
print("Runs with termination warnings:", (optimizer_df["Warnflag"] != 0).sum())
# --------------------------------------------------
# 7. Print summary
# --------------------------------------------------

print("\n--- Pressure GPR: maxls=50 ---")

print(f"LOOCV MAE:  {mae:.10f} Pa")
print(f"LOOCV RMSE: {rmse:.10f} Pa")
print(f"LOOCV R2:   {r2:.10f}")

print(f"\nTotal warnings: {len(warning_log)}")

if warning_log:
    warning_df = pd.DataFrame(warning_log)

    print("\nWarning types:")
    print(warning_df["Warning"].value_counts().to_string())

    print("\nWarnings by fold:")
    print(
        warning_df.groupby("Fold").size().to_string()
    )
else:
    print("No warnings detected.")

print("\nExperiment completed.")
