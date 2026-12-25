
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from project_paths import TABLES_DIR, FIGURES_DIR


# --------------------------------------------------
# 1. Load NSGA-II Pareto solutions
# --------------------------------------------------

df = pd.read_csv(TABLES_DIR / "NSGA2_pareto_results.csv")

df = df.sort_values(
    by="U_inlet_m_s"
).reset_index(drop=True)

velocity = df["U_inlet_m_s"].values
temperature = df["T_objective_K"].values
pressure = df["Pressure_drop_Pa"].values


# --------------------------------------------------
# 2. Define exact velocity points
# --------------------------------------------------

target_velocities = np.arange(0.05, 0.401, 0.05)

T_interp = np.interp(
    target_velocities,
    velocity,
    temperature
)

P_interp = np.interp(
    target_velocities,
    velocity,
    pressure
)


# --------------------------------------------------
# 3. Reference solution
# --------------------------------------------------

T_ref = T_interp[0]
P_ref = P_interp[0]


# --------------------------------------------------
# 4. Engineering trade-off calculations
# --------------------------------------------------

results = pd.DataFrame({
    "U_inlet_m_s": target_velocities,
    "T_objective_K": T_interp,
    "Pressure_drop_Pa": P_interp
})

results["Temperature_Reduction_K"] = (
    T_ref - results["T_objective_K"]
)

results["Pressure_Increase_Pa"] = (
    results["Pressure_drop_Pa"] - P_ref
)

results["Pressure_Increase_percent"] = (
    results["Pressure_Increase_Pa"] / P_ref
) * 100

results["Pressure_Cost_per_K"] = np.where(
    results["Temperature_Reduction_K"] > 0,
    results["Pressure_Increase_Pa"]
    / results["Temperature_Reduction_K"],
    np.nan
)


# --------------------------------------------------
# 5. Print results
# --------------------------------------------------

print("\n========== FINAL ENGINEERING TRADE-OFF ==========")

print("\nReference solution:")
print(f"Velocity: {target_velocities[0]:.3f} m/s")
print(f"Temperature: {T_ref:.6f} K")
print(f"Pressure drop: {P_ref:.6f} Pa")

print("\nInterpolated engineering results:\n")

print(
    results.to_string(
        index=False,
        formatters={
            "U_inlet_m_s": "{:.3f}".format,
            "T_objective_K": "{:.6f}".format,
            "Pressure_drop_Pa": "{:.6f}".format,
            "Temperature_Reduction_K": "{:.6f}".format,
            "Pressure_Increase_Pa": "{:.6f}".format,
            "Pressure_Increase_percent": "{:.2f}".format,
            "Pressure_Cost_per_K": "{:.4f}".format
        }
    )
)


# --------------------------------------------------
# 6. Export results
# --------------------------------------------------

output_file = TABLES_DIR / "Final_Engineering_Tradeoff.csv"

results.to_csv(
    output_file,
    index=False
)


# --------------------------------------------------
# 7. Plot temperature reduction
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    results["U_inlet_m_s"],
    results["Temperature_Reduction_K"],
    marker="o"
)

plt.xlabel("Inlet velocity (m/s)")
plt.ylabel("Temperature reduction (K)")
plt.title("Temperature Reduction vs Inlet Velocity")
plt.grid(True)

plt.tight_layout()

temperature_figure = FIGURES_DIR / "Temperature_Reduction.png"
plt.savefig(temperature_figure, dpi=300)
plt.show()


# --------------------------------------------------
# 8. Plot pressure drop
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    results["U_inlet_m_s"],
    results["Pressure_drop_Pa"],
    marker="s"
)

plt.xlabel("Inlet velocity (m/s)")
plt.ylabel("Pressure drop (Pa)")
plt.title("Pressure Drop vs Inlet Velocity")
plt.grid(True)

plt.tight_layout()

pressure_figure = FIGURES_DIR / "Pressure_Drop.png"
plt.savefig(pressure_figure, dpi=300)
plt.show()


# --------------------------------------------------
# 9. Plot pressure cost per temperature reduction
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    results["U_inlet_m_s"],
    results["Pressure_Cost_per_K"],
    marker="^"
)

plt.xlabel("Inlet velocity (m/s)")
plt.ylabel("Pressure cost (Pa/K)")
plt.title("Hydraulic Cost of Thermal Improvement")
plt.grid(True)

plt.tight_layout()

cost_figure = FIGURES_DIR / "Pressure_Cost_per_K.png"
plt.savefig(cost_figure, dpi=300)
plt.show()


print("\nEngineering trade-off analysis completed.")
print(f"CSV saved to: {output_file}")
print(f"Figures saved to: {FIGURES_DIR}")
