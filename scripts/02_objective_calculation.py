
import pandas as pd

from project_paths import DATA_DIR, TABLES_DIR

# 1. Read original simulation data
df = pd.read_csv(DATA_DIR / "outputs-gpt.csv")

# 2. Define plate volumes (m^3)
V_left = 0.00069336
V_right = 0.00069336

# 3. Calculate volume-weighted average temperature
df["T_objective_K"] = (
    V_left * df["T_left_avg_75s_K"]
    + V_right * df["T_right_avg_75s_K"]
) / (V_left + V_right)

# 4. Display all simulation results
print("\n--- Objective Function Results ---")
print(df[[
    "U_inlet_m_s",
    "T_left_avg_75s_K",
    "T_right_avg_75s_K",
    "T_objective_K"
]].to_string(index=False))

# 5. Find the best measured simulation
best_index = df["T_objective_K"].idxmin()
best_case = df.loc[best_index]

print("\n--- Best Measured CFD Case ---")
print(f"Inlet velocity: {best_case['U_inlet_m_s']:.3f} m/s")
print(f"Objective temperature: {best_case['T_objective_K']:.6f} K")

# 6. Save the updated dataset
output_file = TABLES_DIR / "CHT_objective_results.csv"
df.to_csv(output_file, index=False)

print(f"\nUpdated dataset saved to: {output_file}")
