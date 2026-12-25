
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from project_paths import DATA_DIR, TABLES_DIR


# --------------------------------------------------
# 1. Load data and select Fold 7
# --------------------------------------------------

df = pd.read_csv(DATA_DIR / "master_results_2.csv")

X = df[["U_inlet_m_s"]].values
y = df["Pressure_drop_Pa"].values

fold_index = 6  # Fold 7 (zero-based index)

train_mask = np.arange(len(X)) != fold_index

X_train = X[train_mask]
X_test = X[~train_mask]

y_train = y[train_mask]
y_test = y[~train_mask]

scaler = MinMaxScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# --------------------------------------------------
# 2. Define identical kernel for both experiments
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
# 3. Run experiment for each maxls value
# --------------------------------------------------

all_logs = []
summary = []


for maxls_value in [20, 50]:

    optimizer_log = []

    def custom_optimizer(obj_func, initial_theta, bounds):

        theta_opt, func_min, info = fmin_l_bfgs_b(
            obj_func,
            initial_theta,
            bounds=bounds,
            maxls=maxls_value
        )

        optimizer_log.append({
            "Warnflag": info["warnflag"],
            "Task": info["task"],
            "Function_Evaluations": info["funcalls"],
            "Iterations": info["nit"],
            "Objective_Function": func_min
        })

        return theta_opt, func_min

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

    prediction = model.predict(X_test_scaled)[0]

    fold_log = pd.DataFrame(optimizer_log)
    fold_log.insert(0, "maxls", maxls_value)
    fold_log.insert(
        1,
        "Optimizer_Run",
        range(1, len(fold_log) + 1)
    )

    all_logs.append(fold_log)

    summary.append({
        "maxls": maxls_value,
        "Actual_Pressure_Pa": y_test[0],
        "Predicted_Pressure_Pa": prediction,
        "Absolute_Error_Pa": abs(y_test[0] - prediction),
        "Successful_Runs": int((fold_log["Warnflag"] == 0).sum()),
        "Failed_Runs": int((fold_log["Warnflag"] != 0).sum()),
        "Scikit_Learn_Warnings": len(caught),
        "Final_Kernel": str(model.kernel_)
    })


# --------------------------------------------------
# 4. Save and display results
# --------------------------------------------------

logs_df = pd.concat(all_logs, ignore_index=True)
summary_df = pd.DataFrame(summary)

logs_df.to_csv(
    TABLES_DIR / "Pressure_Fold7_optimizer_comparison.csv",
    index=False
)

summary_df.to_csv(
    TABLES_DIR / "Pressure_Fold7_maxls_comparison.csv",
    index=False
)

print("\n--- Fold 7: maxls comparison ---")
print(summary_df.to_string(index=False))

print("\n--- Optimizer convergence details ---")

for maxls_value in [20, 50]:

    subset = logs_df[logs_df["maxls"] == maxls_value]

    print(f"\nmaxls = {maxls_value}")

    print(
        subset[
            ["Optimizer_Run", "Warnflag", "Iterations", "Function_Evaluations", "Task"]
        ].to_string(index=False)
    )

print("\nExperiment completed.")
