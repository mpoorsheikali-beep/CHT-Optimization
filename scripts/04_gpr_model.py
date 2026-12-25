
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler

from project_paths import TABLES_DIR, FIGURES_DIR

# 1. Read processed CFD data
df = pd.read_csv(TABLES_DIR / "CHT_objective_results.csv")

# 2. Define input and output
X = df[["U_inlet_m_s"]].values
y = df["T_objective_K"].values

# 3. Scale input data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Define GPR kernel
kernel = (
    ConstantKernel(1.0, (1e-3, 1e3))
    * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
    + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-8, 1e-1))
)

# 5. Create and train GPR model
gpr = GaussianProcessRegressor(
    kernel=kernel,
    n_restarts_optimizer=10,
    normalize_y=True,
    random_state=42
)

gpr.fit(X_scaled, y)

# 6. Predict temperature over a dense velocity range
X_test = np.linspace(0.05, 0.40, 300).reshape(-1, 1)
X_test_scaled = scaler.transform(X_test)

y_pred, y_std = gpr.predict(X_test_scaled, return_std=True)

# 7. Plot GPR model
plt.figure(figsize=(10, 6))

plt.scatter(
    X,
    y,
    color="black",
    label="OpenFOAM simulation data",
    zorder=3
)

plt.plot(
    X_test,
    y_pred,
    linewidth=2,
    label="GPR prediction"
)

plt.fill_between(
    X_test.ravel(),
    y_pred - 1.96 * y_std,
    y_pred + 1.96 * y_std,
    alpha=0.2,
    label="95% confidence interval"
)

plt.xlabel("Inlet Air Velocity (m/s)")
plt.ylabel("Volume-weighted Average Temperature (K)")
plt.title("Gaussian Process Regression - CHT")
plt.legend()
plt.grid(True)
plt.tight_layout()

# 8. Save figure
output_file = FIGURES_DIR / "GPR_model.png"
plt.savefig(output_file, dpi=300)
plt.show()

# 9. Display model information
print("\n--- Trained GPR Model ---")
print("Optimized kernel:")
print(gpr.kernel_)

print("\nModel training completed successfully.")
print(f"Figure saved to: {output_file}")
