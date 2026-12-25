
import pandas as pd
import numpy as np

from project_paths import TABLES_DIR


# --------------------------------------------------
# 1. Load NSGA-II Pareto solutions
# --------------------------------------------------

df = pd.read_csv(TABLES_DIR / "NSGA2_pareto_results.csv")


# --------------------------------------------------
# 2. Define decision criteria
# --------------------------------------------------

criteria = [
    "T_objective_K",
    "Pressure_drop_Pa"
]

# Both objectives are cost criteria (lower is better)
weights = np.array([0.5, 0.5])


# --------------------------------------------------
# 3. Normalize decision matrix
# --------------------------------------------------

X = df[criteria].values

# Min-Max normalization
# Both objectives are cost criteria

X_min = np.min(X, axis=0)
X_max = np.max(X, axis=0)

R = (X - X_min) / (X_max - X_min)


# --------------------------------------------------
# 4. Apply weights
# --------------------------------------------------

V = R * weights

print("\n----- TOPSIS Normalized Weighted Matrix -----")
print("Weights:", weights)
print("\nFirst 5 solutions:")
print(V[:5])


# --------------------------------------------------
# 5. Determine ideal best and ideal worst
# --------------------------------------------------

# Both criteria are minimized
ideal_best = np.min(V, axis=0)
ideal_worst = np.max(V, axis=0)

print("\n----- Ideal Solutions -----")

print("Ideal Best:")
print(ideal_best)

print("\nIdeal Worst:")
print(ideal_worst)


# --------------------------------------------------
# 6. Calculate distances
# --------------------------------------------------

distance_best = np.sqrt(
    np.sum((V - ideal_best)**2, axis=1)
)

distance_worst = np.sqrt(
    np.sum((V - ideal_worst)**2, axis=1)
)


# --------------------------------------------------
# 7. Calculate TOPSIS closeness coefficient
# --------------------------------------------------

df["TOPSIS_Score"] = (
    distance_worst /
    (distance_best + distance_worst)
)

print("\n----- TOPSIS Scores -----")

print(
    df[
        [
            "U_inlet_m_s",
            "T_objective_K",
            "Pressure_drop_Pa",
            "TOPSIS_Score"
        ]
    ].head()
)


# --------------------------------------------------
# 8. Rank solutions
# --------------------------------------------------

df = df.sort_values(
    by="TOPSIS_Score",
    ascending=False
).reset_index(drop=True)

df["Rank"] = np.arange(1, len(df) + 1)


# --------------------------------------------------
# 9. Display top 10 solutions
# --------------------------------------------------

print("\n----- TOP 10 TOPSIS Solutions -----")

print(
    df[
        [
            "Rank",
            "U_inlet_m_s",
            "T_objective_K",
            "Pressure_drop_Pa",
            "TOPSIS_Score"
        ]
    ].head(10).to_string(index=False)
)


# --------------------------------------------------
# 10. Save ranked results
# --------------------------------------------------

output_file = TABLES_DIR / "TOPSIS_ranked_results.csv"

df.to_csv(
    output_file,
    index=False
)

print(f"\nRanked results saved to: {output_file}")
