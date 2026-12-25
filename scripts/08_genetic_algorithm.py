
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from project_paths import TABLES_DIR, FIGURES_DIR

# 1. Load OpenFOAM simulation data
df = pd.read_csv(TABLES_DIR / "CHT_objective_results.csv")

X = df[["U_inlet_m_s"]].values
y = df["T_objective_K"].values

# 2. Train GPR surrogate model
kernel = (
    ConstantKernel(1.0, (1e-3, 1e3))
    * RBF(length_scale=0.1, length_scale_bounds=(1e-3, 1e2))
    + WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-10, 1e-2))
)

gpr = GaussianProcessRegressor(
    kernel=kernel,
    n_restarts_optimizer=10,
    normalize_y=True,
    random_state=42
)

gpr.fit(X, y)

# 3. GA settings
POP_SIZE = 30
GENERATIONS = 50
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.15

LOWER_BOUND = 0.05
UPPER_BOUND = 0.40

# 4. Initialize population
population = np.random.uniform(
    LOWER_BOUND, UPPER_BOUND, POP_SIZE
)

best_history = []

# 5. Fitness function
def fitness(u):
    temperature = gpr.predict(np.array([[u]]))[0]
    return temperature

# 6. Genetic Algorithm
for generation in range(GENERATIONS):

    # Evaluate population
    scores = np.array([fitness(u) for u in population])

    # Sort population (lower temperature is better)
    sorted_indices = np.argsort(scores)
    population = population[sorted_indices]
    scores = scores[sorted_indices]

    best_history.append(scores[0])

    # Elitism: preserve the best solution
    new_population = [population[0]]

    while len(new_population) < POP_SIZE:

        # Tournament selection
        candidates = np.random.choice(POP_SIZE, 3, replace=False)
        parent1 = population[candidates[np.argmin(scores[candidates])]]

        candidates = np.random.choice(POP_SIZE, 3, replace=False)
        parent2 = population[candidates[np.argmin(scores[candidates])]]

        # Crossover
        if np.random.rand() < CROSSOVER_RATE:
            alpha = np.random.rand()
            child = alpha * parent1 + (1 - alpha) * parent2
        else:
            child = parent1

        # Mutation
        if np.random.rand() < MUTATION_RATE:
            child += np.random.normal(0, 0.02)

        # Enforce bounds
        child = np.clip(child, LOWER_BOUND, UPPER_BOUND)

        new_population.append(child)

    population = np.array(new_population)

# 7. Final result
final_scores = np.array([fitness(u) for u in population])
best_index = np.argmin(final_scores)

best_velocity = population[best_index]
best_temperature = final_scores[best_index]

print("\n----- Genetic Algorithm Results -----")
print(f"Best inlet velocity: {best_velocity:.6f} m/s")
print(f"Predicted minimum temperature: {best_temperature:.6f} K")

# 8. Plot convergence history
plt.figure(figsize=(8, 5))
plt.plot(range(1, GENERATIONS + 1), best_history, marker="o")

plt.xlabel("Generation")
plt.ylabel("Best Predicted Temperature (K)")
plt.title("GA Convergence History")
plt.grid(True)
plt.tight_layout()

output_file = FIGURES_DIR / "GA_convergence.png"
plt.savefig(output_file, dpi=300)
plt.show()

print("Genetic Algorithm completed successfully.")
print(f"Figure saved to: {output_file}")
