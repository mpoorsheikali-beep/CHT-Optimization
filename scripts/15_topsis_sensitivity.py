
import numpy as np
import pandas as pd

from project_paths import TABLES_DIR


# --------------------------------------------------
# 1. Load NSGA-II Pareto solutions
# --------------------------------------------------

df = pd.read_csv(TABLES_DIR / "NSGA2_pareto_results.csv")

criteria = [
    "T_objective_K",
    "Pressure_drop_Pa"
]

X = df[criteria].values


# --------------------------------------------------
# 2. Min-Max normalization
# --------------------------------------------------

X_min = np.min(X, axis=0)
X_max = np.max(X, axis=0)

R = (X - X_min) / (X_max - X_min)


# --------------------------------------------------
# 3. Define weight scenarios
# --------------------------------------------------

scenarios = {
    "Temperature_70_Pressure_30": [0.7, 0.3],
    "Equal_Weights_50_50": [0.5, 0.5],
    "Temperature_30_Pressure_70": [0.3, 0.7]
}


# --------------------------------------------------
# 4. TOPSIS sensitivity analysis
# --------------------------------------------------

for scenario, weights in scenarios.items():

    weights = np.array(weights)

    V = R * weights

    # Both criteria are cost criteria (minimize)
    ideal_best = np.min(V, axis=0)
    ideal_worst = np.max(V, axis=0)

    distance_best = np.sqrt(
        np.sum((V - ideal_best) ** 2, axis=1)
    )

    distance_worst = np.sqrt(
        np.sum((V - ideal_worst) ** 2, axis=1)
    )

    scores = distance_worst / (
        distance_best + distance_worst
    )

    df[f"{scenario}_Score"] = scores

    df[f"{scenario}_Rank"] = (
        pd.Series(scores)
        .rank(method="min", ascending=False)
        .astype(int)
    )

    # Display the best solution
    best_index = np.argmax(scores)

    best_solution = df.iloc[best_index]

    print("\n----------------------------------------")
    print(f"Scenario: {scenario}")
    print(f"Weights: {weights}")

    print("\nBest solution:")

    print(
        f"Velocity: {best_solution['U_inlet_m_s']:.6f} m/s"
    )

    print(
        f"Temperature: {best_solution['T_objective_K']:.6f} K"
    )

    print(
        f"Pressure drop: {best_solution['Pressure_drop_Pa']:.6f} Pa"
    )

    print(
        f"TOPSIS Score: {best_solution[f'{scenario}_Score']:.6f}"
    )

    print("\nTop 5 solutions:")

    top5 = df.nlargest(5, f"{scenario}_Score")

    print(
        top5[
            [
                "U_inlet_m_s",
                "T_objective_K",
                "Pressure_drop_Pa",
                f"{scenario}_Score"
            ]
        ].to_string(index=False)
    )


# --------------------------------------------------
# 5. Export results
# --------------------------------------------------

output_file = TABLES_DIR / "TOPSIS_sensitivity_results.csv"

df.to_csv(
    output_file,
    index=False
)

print("\nSensitivity analysis completed.")
print(f"Results saved to: {output_file}")
