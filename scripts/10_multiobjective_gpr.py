
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    WhiteKernel
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from project_paths import DATA_DIR, TABLES_DIR, FIGURES_DIR

# --------------------------------------------------
# 1. Load OpenFOAM simulation data
# --------------------------------------------------

df = pd.read_csv(DATA_DIR / "master_results_2.csv")
df = df.dropna(axis=1, how="all")

X = df[["U_inlet_m_s"]].values
U_min = X.min()
U_max = X.max()

X_scaled = (X - U_min) / (U_max - U_min)

# Objective 1: Cooling performance
y_T = (
    df["T_left_avg_75s_K"] +
    df["T_right_avg_75s_K"]
) / 2

# Objective 2: Pressure drop
y_P = df["Pressure_drop_Pa"].values

# --------------------------------------------------
# 2. Define GPR model
# --------------------------------------------------

def create_gpr():

    kernel = (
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

    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        normalize_y=True,
        random_state=42
    )

# --------------------------------------------------
# 3. Train two independent GPR models
# --------------------------------------------------

gpr_T = create_gpr()
gpr_P = create_gpr()

gpr_T.fit(X_scaled, y_T)
gpr_P.fit(X_scaled, y_P)

print("\n----- Trained GPR Models -----")

print("\nTemperature model kernel:")
print(gpr_T.kernel_)

print("\nPressure drop model kernel:")
print(gpr_P.kernel_)


# --------------------------------------------------
# 4. LOOCV validation
# --------------------------------------------------

def perform_loocv(X_raw, y):

    actual = []
    predicted = []

    y = np.asarray(y)

    for i in range(len(X_raw)):

        # Leave one observation out
        X_train_raw = np.delete(X_raw, i, axis=0)
        y_train = np.delete(y, i)

        X_test_raw = X_raw[i].reshape(1, -1)

        # Scale using training data only
        U_train_min = X_train_raw.min()
        U_train_max = X_train_raw.max()

        X_train_scaled = (
            (X_train_raw - U_train_min) /
            (U_train_max - U_train_min)
        )

        X_test_scaled = (
            (X_test_raw - U_train_min) /
            (U_train_max - U_train_min)
        )

        # Train and predict
        model = create_gpr()
        model.fit(X_train_scaled, y_train)

        prediction = model.predict(X_test_scaled)[0]

        actual.append(y[i])
        predicted.append(prediction)

    actual = np.array(actual)
    predicted = np.array(predicted)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    return actual, predicted, mae, rmse, r2


# Use raw input data for LOOCV
T_actual, T_predicted, T_mae, T_rmse, T_r2 = perform_loocv(X, y_T)

P_actual, P_predicted, P_mae, P_rmse, P_r2 = perform_loocv(X, y_P)

print("\n----- LOOCV Point-by-Point Errors -----")

results = pd.DataFrame({
    "Velocity_m_s": X.ravel(),
    "T_actual_K": T_actual,
    "T_predicted_K": T_predicted,
    "T_error_K": T_actual - T_predicted,
    "P_actual_Pa": P_actual,
    "P_predicted_Pa": P_predicted,
    "P_error_Pa": P_actual - P_predicted
})

print(results.round(8).to_string(index=False))

output_file = TABLES_DIR / "LOOCV_pointwise_errors.csv"
results.to_csv(output_file, index=False)

print(f"\nLOOCV errors saved to: {output_file}")

print("\n----- LOOCV Validation Results -----")

print("\nTemperature Model:")
print(f"MAE  : {T_mae:.9f} K")
print(f"RMSE : {T_rmse:.9f} K")
print(f"R2   : {T_r2:.6f}")

print("\nPressure Drop Model:")
print(f"MAE  : {P_mae:.9f} Pa")
print(f"RMSE : {P_rmse:.9f} Pa")
print(f"R2   : {P_r2:.6f}")


# --------------------------------------------------
# 5. Generate predictions over the velocity range
# --------------------------------------------------

U_test = np.linspace(U_min, U_max, 500).reshape(-1, 1)

U_test_scaled = (U_test - U_min) / (U_max - U_min)

T_mean, T_std = gpr_T.predict(U_test_scaled, return_std=True)
P_mean, P_std = gpr_P.predict(U_test_scaled, return_std=True)

# --------------------------------------------------
# 6. Plot temperature prediction
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.scatter(
    X.ravel(), y_T,
    color="black",
    label="OpenFOAM data"
)

plt.plot(
    U_test.ravel(), T_mean,
    label="GPR prediction"
)

plt.fill_between(
    U_test.ravel(),
    T_mean - 1.96 * T_std,
    T_mean + 1.96 * T_std,
    alpha=0.2,
    label="95% prediction interval"
)

plt.xlabel("Inlet Air Velocity (m/s)")
plt.ylabel("Volume-Average Temperature (K)")
plt.title("GPR Temperature Model")
plt.legend()
plt.grid(True)
plt.tight_layout()

temperature_figure = FIGURES_DIR / "GPR_temperature_model.png"
plt.savefig(temperature_figure, dpi=300)
plt.show()

# --------------------------------------------------
# 7. Plot pressure drop prediction
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.scatter(
    X.ravel(), y_P,
    color="black",
    label="OpenFOAM data"
)

plt.plot(
    U_test.ravel(), P_mean,
    label="GPR prediction"
)

plt.fill_between(
    U_test.ravel(),
    P_mean - 1.96 * P_std,
    P_mean + 1.96 * P_std,
    alpha=0.2,
    label="95% prediction interval"
)

plt.xlabel("Inlet Air Velocity (m/s)")
plt.ylabel("Pressure Drop (Pa)")
plt.title("GPR Pressure Drop Model")
plt.legend()
plt.grid(True)
plt.tight_layout()

pressure_figure = FIGURES_DIR / "GPR_pressure_model.png"
plt.savefig(pressure_figure, dpi=300)
plt.show()

print("\nMulti-objective GPR analysis completed successfully.")
print(f"Figures saved to: {FIGURES_DIR}")
