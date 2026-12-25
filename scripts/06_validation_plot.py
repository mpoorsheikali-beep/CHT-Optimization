
import pandas as pd
import matplotlib.pyplot as plt

from project_paths import TABLES_DIR, FIGURES_DIR

# Load LOOCV results
df = pd.read_csv(TABLES_DIR / "GPR_LOOCV_results.csv")

# Extract data
actual = df["Actual_Temperature_K"]
predicted = df["Predicted_Temperature_K"]
velocity = df["U_inlet_m_s"]
error = df["Error_K"]

# Figure 1: Actual vs Predicted
plt.figure(figsize=(7, 6))

plt.scatter(actual, predicted, marker="o")

lower = min(actual.min(), predicted.min())
upper = max(actual.max(), predicted.max())

plt.plot([lower, upper], [lower, upper], "--")

plt.xlabel("Actual Temperature (K)")
plt.ylabel("Predicted Temperature (K)")
plt.title("GPR LOOCV: Actual vs Predicted")
plt.grid(True)
plt.tight_layout()

output_file_1 = FIGURES_DIR / "GPR_actual_vs_predicted.png"
plt.savefig(output_file_1, dpi=300)
plt.show()

# Figure 2: Prediction error
plt.figure(figsize=(8, 5))

plt.scatter(velocity, error, marker="o")
plt.axhline(0, linestyle="--")

plt.xlabel("Inlet Air Velocity (m/s)")
plt.ylabel("Prediction Error (K)")
plt.title("GPR LOOCV Prediction Error")
plt.grid(True)
plt.tight_layout()

output_file_2 = FIGURES_DIR / "GPR_prediction_error.png"
plt.savefig(output_file_2, dpi=300)
plt.show()

print("Validation plots generated successfully.")
print(f"Figures saved to: {FIGURES_DIR}")
