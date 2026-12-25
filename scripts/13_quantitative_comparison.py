
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist

from project_paths import TABLES_DIR


# --------------------------------------------------
# 1. Load Pareto fronts
# --------------------------------------------------

openfoam = pd.read_csv(TABLES_DIR / "pareto_results.csv")
nsga2 = pd.read_csv(TABLES_DIR / "NSGA2_pareto_results.csv")


# --------------------------------------------------
# 2. Extract objective values
# --------------------------------------------------

objectives_openfoam = openfoam[
    ["T_objective_K", "Pressure_drop_Pa"]
].to_numpy()

objectives_nsga2 = nsga2[
    ["T_objective_K", "Pressure_drop_Pa"]
].to_numpy()


# --------------------------------------------------
# 3. Normalize objectives
# --------------------------------------------------

all_objectives = np.vstack((
    objectives_openfoam,
    objectives_nsga2
))

minimum = all_objectives.min(axis=0)
maximum = all_objectives.max(axis=0)

openfoam_normalized = (
    objectives_openfoam - minimum
) / (maximum - minimum)

nsga2_normalized = (
    objectives_nsga2 - minimum
) / (maximum - minimum)


# --------------------------------------------------
# 4. Calculate nearest distances
# --------------------------------------------------

distances = cdist(
    nsga2_normalized,
    openfoam_normalized,
    metric="euclidean"
)

nearest_distances = distances.min(axis=1)


# --------------------------------------------------
# 5. Statistical analysis
# --------------------------------------------------

print("\n----- Quantitative Pareto Comparison -----")

print("OpenFOAM Pareto points:", len(openfoam))
print("NSGA-II Pareto points:", len(nsga2))

print("\nNearest-distance statistics:")

print("Mean distance:", nearest_distances.mean())
print("Maximum distance:", nearest_distances.max())
print("Minimum distance:", nearest_distances.min())
print("Median distance:", np.median(nearest_distances))


# --------------------------------------------------
# 6. Identify largest deviations
# --------------------------------------------------

results = nsga2.copy()

results["Nearest_OpenFOAM_Pareto_Distance"] = (
    nearest_distances
)

largest_errors = results.nlargest(
    10,
    "Nearest_OpenFOAM_Pareto_Distance"
)

print("\nTop 10 largest deviations:")

print(
    largest_errors[
        [
            "U_inlet_m_s",
            "T_objective_K",
            "Pressure_drop_Pa",
            "Nearest_OpenFOAM_Pareto_Distance"
        ]
    ].to_string(index=False)
)


# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

output_file = TABLES_DIR / "Quantitative_Pareto_Comparison.csv"

results.to_csv(
    output_file,
    index=False
)

print(f"\nResults saved to: {output_file}")
