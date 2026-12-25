
import pandas as pd
import matplotlib.pyplot as plt

from project_paths import DATA_DIR, TABLES_DIR, FIGURES_DIR


# --------------------------------------------------
# 1. Load OpenFOAM simulation results
# --------------------------------------------------

openfoam = pd.read_csv(DATA_DIR / "master_results_2.csv")
openfoam = openfoam.dropna(axis=1, how="all")

openfoam["T_objective_K"] = (
    openfoam["T_left_avg_75s_K"] +
    openfoam["T_right_avg_75s_K"]
) / 2


# --------------------------------------------------
# 2. Load Pareto results from OpenFOAM data
# --------------------------------------------------

openfoam_pareto = pd.read_csv(TABLES_DIR / "pareto_results.csv")


# --------------------------------------------------
# 3. Load NSGA-II results
# --------------------------------------------------

nsga2 = pd.read_csv(TABLES_DIR / "NSGA2_pareto_results.csv")


# --------------------------------------------------
# 4. Plot comparison
# --------------------------------------------------

plt.figure(figsize=(9, 7))

plt.scatter(
    openfoam["Pressure_drop_Pa"],
    openfoam["T_objective_K"],
    color="gray",
    marker="o",
    s=45,
    label="OpenFOAM simulation data"
)

plt.scatter(
    openfoam_pareto["Pressure_drop_Pa"],
    openfoam_pareto["T_objective_K"],
    color="blue",
    marker="s",
    s=65,
    label="OpenFOAM Pareto front"
)

plt.scatter(
    nsga2["Pressure_drop_Pa"],
    nsga2["T_objective_K"],
    color="red",
    marker=".",
    s=25,
    label="GPR + NSGA-II"
)

plt.xlabel("Pressure Drop (Pa)")
plt.ylabel("Average Temperature (K)")

plt.title("Comparison of OpenFOAM and NSGA-II Pareto Fronts")

plt.grid(True)
plt.legend()
plt.tight_layout()

figure_file = FIGURES_DIR / "Pareto_comparison.png"

plt.savefig(
    figure_file,
    dpi=300
)

plt.show()


# --------------------------------------------------
# 5. Print summary
# --------------------------------------------------

print("\n----- Pareto Comparison Summary -----")

print("Number of OpenFOAM simulations:", len(openfoam))
print("Number of OpenFOAM Pareto points:", len(openfoam_pareto))
print("Number of NSGA-II Pareto points:", len(nsga2))

print("\nOpenFOAM temperature range:")
print(
    openfoam["T_objective_K"].min(),
    "to",
    openfoam["T_objective_K"].max()
)

print("\nNSGA-II predicted temperature range:")
print(
    nsga2["T_objective_K"].min(),
    "to",
    nsga2["T_objective_K"].max()
)

print("\nOpenFOAM pressure drop range:")
print(
    openfoam["Pressure_drop_Pa"].min(),
    "to",
    openfoam["Pressure_drop_Pa"].max()
)

print("\nNSGA-II predicted pressure drop range:")
print(
    nsga2["Pressure_drop_Pa"].min(),
    "to",
    nsga2["Pressure_drop_Pa"].max()
)

print("\nPareto comparison completed successfully.")
print(f"Figure saved to: {figure_file}")
