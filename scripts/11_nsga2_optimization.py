
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from project_paths import DATA_DIR, TABLES_DIR, FIGURES_DIR


# --------------------------------------------------
# 1. Load OpenFOAM simulation data
# --------------------------------------------------

data = pd.read_csv(DATA_DIR / "master_results_2.csv")
data = data.dropna(axis=1, how="all")

X = data[["U_inlet_m_s"]].values

U_min = X.min()
U_max = X.max()
X_scaled = (X - U_min) / (U_max - U_min)

y_T = (
    data["T_left_avg_75s_K"] +
    data["T_right_avg_75s_K"]
) / 2

y_P = data["Pressure_drop_Pa"]


# --------------------------------------------------
# 2. Train GPR surrogate models
# --------------------------------------------------

def create_gpr():

    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * RBF(
            length_scale=0.1,
            length_scale_bounds=(1e-3, 1e2)
        )
        + WhiteKernel(
            noise_level=1e-6,
            noise_level_bounds=(1e-10, 1e-2)
        )
    )

    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        normalize_y=True,
        random_state=42
    )


temperature_model = create_gpr()
pressure_model = create_gpr()

temperature_model.fit(X_scaled, y_T)
pressure_model.fit(X_scaled, y_P)

print("\n----- Trained GPR Models in NSGA-II -----")

print("\nTemperature model kernel:")
print(temperature_model.kernel_)

print("\nPressure drop model kernel:")
print(pressure_model.kernel_)


# --------------------------------------------------
# 3. Define multi-objective optimization problem
# --------------------------------------------------

class CHTOptimization(ElementwiseProblem):

    def __init__(self):
        super().__init__(
            n_var=1,
            n_obj=2,
            n_ieq_constr=0,
            xl=np.array([0.05]),
            xu=np.array([0.40])
        )

    def _evaluate(self, x, out, *args, **kwargs):

        velocity = np.array([[x[0]]])
        velocity_scaled = (velocity - U_min) / (U_max - U_min)

        predicted_temperature = temperature_model.predict(velocity_scaled)[0]
        predicted_pressure = pressure_model.predict(velocity_scaled)[0]

        out["F"] = [
            predicted_temperature,
            predicted_pressure
        ]


# --------------------------------------------------
# 4. Run NSGA-II
# --------------------------------------------------

problem = CHTOptimization()

algorithm = NSGA2(
    pop_size=100,
    eliminate_duplicates=True
)

termination = get_termination("n_gen", 200)

result = minimize(
    problem,
    algorithm,
    termination,
    seed=42,
    verbose=True
)


# --------------------------------------------------
# 5. Extract Pareto-optimal solutions
# --------------------------------------------------

pareto_velocity = result.X[:, 0]
pareto_temperature = result.F[:, 0]
pareto_pressure = result.F[:, 1]

pareto_results = pd.DataFrame({
    "U_inlet_m_s": pareto_velocity,
    "T_objective_K": pareto_temperature,
    "Pressure_drop_Pa": pareto_pressure
})

pareto_results = pareto_results.sort_values(
    by="U_inlet_m_s"
)

output_file = TABLES_DIR / "NSGA2_pareto_results.csv"

pareto_results.to_csv(
    output_file,
    index=False
)

print("\n----- NSGA-II Pareto Solutions -----")
print(pareto_results.to_string(index=False))

print(f"\nPareto results saved to: {output_file}")


# --------------------------------------------------
# 6. Plot Pareto front
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    pareto_pressure,
    pareto_temperature,
    s=45,
    label="NSGA-II Pareto solutions"
)

plt.xlabel("Pressure Drop (Pa)")
plt.ylabel("Average Temperature (K)")
plt.title("NSGA-II Multi-objective Optimization")
plt.grid(True)
plt.legend()
plt.tight_layout()

figure_file = FIGURES_DIR / "NSGA2_pareto_front.png"

plt.savefig(figure_file, dpi=300)
plt.show()

print("\nNSGA-II optimization completed successfully.")
print(f"Figure saved to: {figure_file}")
