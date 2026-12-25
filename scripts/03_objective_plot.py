
import pandas as pd
import matplotlib.pyplot as plt

from project_paths import TABLES_DIR, FIGURES_DIR

# 1. Load objective results
df = pd.read_csv(TABLES_DIR / "CHT_objective_results.csv")

# 2. Plot inlet velocity vs objective temperature
plt.figure(figsize=(8, 5))

plt.plot(
    df["U_inlet_m_s"],
    df["T_objective_K"],
    marker="o",
    linestyle="-"
)

plt.xlabel("Inlet Velocity (m/s)")
plt.ylabel("Objective Temperature (K)")
plt.title("CHT Objective Function")
plt.grid(True)

# 3. Save figure
output_file = FIGURES_DIR / "CHT_objective_plot.png"
plt.savefig(output_file, dpi=300, bbox_inches="tight")

plt.show()

print(f"Figure saved to: {output_file}")
