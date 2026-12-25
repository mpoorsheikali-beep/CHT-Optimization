
import pandas as pd
import matplotlib.pyplot as plt

from project_paths import DATA_DIR, TABLES_DIR, FIGURES_DIR

# 1. Load OpenFOAM simulation data
df = pd.read_csv(DATA_DIR / "master_results_2.csv")

# 2. Remove empty columns
df = df.dropna(axis=1, how="all")

# 3. Calculate volume-average temperature
df["T_objective_K"] = (
    df["T_left_avg_75s_K"] +
    df["T_right_avg_75s_K"]
) / 2

# 4. Identify Pareto-optimal points
pareto_indices = []

for i in range(len(df)):
    current_T = df.loc[i, "T_objective_K"]
    current_P = df.loc[i, "Pressure_drop_Pa"]

    dominated = False

    for j in range(len(df)):
        if i == j:
            continue

        other_T = df.loc[j, "T_objective_K"]
        other_P = df.loc[j, "Pressure_drop_Pa"]

        if (
            other_T <= current_T
            and other_P <= current_P
            and (
                other_T < current_T
                or other_P < current_P
            )
        ):
            dominated = True
            break

    if not dominated:
        pareto_indices.append(i)

pareto_df = df.iloc[pareto_indices].copy()
pareto_df = pareto_df.sort_values("Pressure_drop_Pa")

# 5. Print results
print("\n----- OpenFOAM Multi-Objective Analysis -----")

print("\nAll simulation results:")
print(df[[
    "U_inlet_m_s",
    "T_objective_K",
    "Pressure_drop_Pa"
]].to_string(index=False))

print("\nPareto-optimal solutions:")
print(pareto_df[[
    "U_inlet_m_s",
    "T_objective_K",
    "Pressure_drop_Pa"
]].to_string(index=False))

# 6. Save results
multiobjective_file = TABLES_DIR / "multiobjective_results.csv"
pareto_file = TABLES_DIR / "pareto_results.csv"

df.to_csv(multiobjective_file, index=False)
pareto_df.to_csv(pareto_file, index=False)

# 7. Plot Pareto front
plt.figure(figsize=(8, 6))

plt.scatter(
    df["Pressure_drop_Pa"],
    df["T_objective_K"],
    label="OpenFOAM simulation data"
)

plt.plot(
    pareto_df["Pressure_drop_Pa"],
    pareto_df["T_objective_K"],
    marker="o",
    linestyle="--",
    label="Pareto front"
)

plt.xlabel("Pressure Drop (Pa)")
plt.ylabel("Volume-Average Temperature (K)")
plt.title("Pareto Analysis: Cooling vs Pressure Drop")
plt.legend()
plt.grid(True)
plt.tight_layout()

figure_file = FIGURES_DIR / "Pareto_front.png"
plt.savefig(figure_file, dpi=300)
plt.show()

print("\nPareto analysis completed successfully.")
print(f"Tables saved to: {TABLES_DIR}")
print(f"Figure saved to: {figure_file}")
