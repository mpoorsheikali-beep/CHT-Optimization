
import pandas as pd
import numpy as np

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from project_paths import TABLES_DIR

# 1. Load data
df = pd.read_csv(TABLES_DIR / "CHT_objective_results.csv")

X = df[["U_inlet_m_s"]].values
y = df["T_objective_K"].values

# 2. Define LOOCV
loo = LeaveOneOut()

y_true = []
y_pred = []

# 3. Perform Leave-One-Out Cross-Validation
for train_index, test_index in loo.split(X):

    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # Scale input using training data only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Define GPR kernel
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
        + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-8, 1e-1))
    )

    # Train model
    model = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=5,
        normalize_y=True,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    # Predict the omitted point
    prediction = model.predict(X_test_scaled)

    y_true.append(y_test[0])
    y_pred.append(prediction[0])

# 4. Calculate validation metrics
y_true = np.array(y_true)
y_pred = np.array(y_pred)

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)

# 5. Display results
print("\n--- LOOCV Validation Results ---")
print(f"MAE  : {mae:.8f} K")
print(f"RMSE : {rmse:.8f} K")
print(f"R2   : {r2:.6f}")

# 6. Compare actual and predicted values
results = pd.DataFrame({
    "Actual_Temperature_K": y_true,
    "Predicted_Temperature_K": y_pred,
    "Error_K": y_true - y_pred
})

print("\n--- Actual vs Predicted ---")
print(results.to_string(index=False))

# 7. Save validation results
results.insert(0, "U_inlet_m_s", X.ravel())

output_file = TABLES_DIR / "GPR_LOOCV_results.csv"
results.to_csv(output_file, index=False)

print(f"\nLOOCV results saved to: {output_file}")
