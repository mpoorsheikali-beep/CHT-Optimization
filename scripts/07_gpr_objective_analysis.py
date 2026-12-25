
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from project_paths import TABLES_DIR, FIGURES_DIR

# 1. Load OpenFOAM results
df = pd.read_csv(TABLES_DIR / "CHT_objective_results.csv")

X = df[["U_inlet_m_s"]].values
y = df["T_objective_K"].values

# 2. Define GPR kernel
kernel = (
    ConstantKernel(1.0, (1e-3, 1e3))
    * RBF(length_scale=0.1, length_scale_bounds=(1e-3, 1e2))
    + WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-10, 1e-2))
)

# 3. Train GPR model
gpr = GaussianProcessRegressor(
    kernel=kernel,
    n_restarts_optimizer=10,
    normalize_y=True,
    random_state=42
)

gpr.fit(X, y)

# 4. Generate 500 velocity values
U_test = np.linspace(0.05, 0.4, 500).reshape(-1, 1)

# 5. Predict temperature and uncertainty
T_pred, T_std = gpr.predict(U_test, return_std=True)

# 6. Find minimum predicted temperature
min_index = np.argmin(T_pred)

U_min = U_test[min_index, 0]
T_min = T_pred[min_index]

print("----- GPR Objective Analysis -----")
print(f"Predicted minimum velocity: {U_min:.5f} m/s")
print(f"Predicted minimum temperature: {T_min:.6f} K")
print(f"Optimized kernel: {gpr.kernel_}")

# 7. Plot objective function
plt.figure(figsize=(9, 6))

plt.scatter(
    X.ravel(), y,
    color="black",
    label="OpenFOAM simulation data",
    zorder=3
)

plt.plot(
    U_test.ravel(), T_pred,
    label="GPR prediction"
)

plt.fill_between(
    U_test.ravel(),
    T_pred - 1.96 * T_std,
    T_pred + 1.96 * T_std,
    alpha=0.2,
    label="95% confidence interval"
)

plt.scatter(
    U_min, T_min,
    marker="*",
    s=180,
    label="Predicted minimum"
)

plt.xlabel("Inlet Air Velocity (m/s)")
plt.ylabel("Volume-Average Temperature (K)")
plt.title("GPR Objective Function Analysis")
plt.legend()
plt.grid(True)
plt.tight_layout()

output_file = FIGURES_DIR / "GPR_objective_analysis.png"
plt.savefig(output_file, dpi=300)
plt.show()

print("Objective analysis completed successfully.")
print(f"Figure saved to: {output_file}")
