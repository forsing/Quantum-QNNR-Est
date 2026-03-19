"""
QNNR - Quantum Neural Network Regressor
(Estimator)
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import random
from scipy.optimize import minimize as scipy_minimize
from qiskit.circuit.library import ZZFeatureMap, TwoLocal
from qiskit.quantum_info import Statevector, Pauli
from qiskit_machine_learning.utils import algorithm_globals

SEED = 39
np.random.seed(SEED)
random.seed(SEED)
algorithm_globals.random_seed = SEED

CSV_DRAWN = "/Users/4c/Desktop/GHQ/data/loto7hh_4582_k22.csv"
CSV_ALL   = "/Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv"

MIN_VAL = [1, 2, 3, 4, 5, 6, 7]
MAX_VAL = [33, 34, 35, 36, 37, 38, 39]
NUM_QUBITS = 5
NUM_LAYERS = 2
MAXITER = 200
FD_EPS = 1e-3
LR = 0.15


def load_draws():
    df = pd.read_csv(CSV_DRAWN)
    return df.values


def build_empirical(draws, pos):
    n_states = 1 << NUM_QUBITS
    freq = np.zeros(n_states)
    for row in draws:
        v = int(row[pos]) - MIN_VAL[pos]
        if v >= n_states:
            v = v % n_states
        freq[v] += 1
    return freq / freq.sum()


def value_to_features(v):
    theta = v * np.pi / 31.0
    return np.array([theta * (k + 1) for k in range(NUM_QUBITS)])


class QuantumEstimatorRegressor:
    def __init__(self):
        self.feature_map = ZZFeatureMap(feature_dimension=NUM_QUBITS, reps=1)
        self.ansatz = TwoLocal(
            num_qubits=NUM_QUBITS,
            rotation_blocks='ry',
            entanglement_blocks='cz',
            entanglement='linear',
            reps=NUM_LAYERS
        )
        self.observable = Pauli("Z" * NUM_QUBITS)
        self.circuit = self.feature_map.compose(self.ansatz)
        self.num_params = len(self.ansatz.parameters)
        self.theta = np.zeros(self.num_params, dtype=float)

    def _predict_single(self, x, theta):
        param_dict = {}
        for p, val in zip(self.feature_map.parameters, x):
            param_dict[p] = float(val)
        for p, val in zip(self.ansatz.parameters, theta):
            param_dict[p] = float(val)
        bound = self.circuit.assign_parameters(param_dict)
        sv = Statevector.from_instruction(bound)
        exp_val = sv.expectation_value(self.observable).real
        return float(exp_val)

    def predict(self, X):
        return np.array([self._predict_single(x, self.theta) for x in X])

    def fit(self, X, y):
        def loss(theta):
            preds = np.array([self._predict_single(x, theta) for x in X])
            return float(np.mean((preds - y) ** 2))

        res = scipy_minimize(loss, self.theta, method='COBYLA',
                             options={'maxiter': MAXITER, 'rhobeg': 0.3})
        self.theta = res.x
        return res.fun


def greedy_combo(dists):
    combo = []
    used = set()
    for pos in range(7):
        ranked = sorted(enumerate(dists[pos]),
                        key=lambda x: x[1], reverse=True)
        for mv, score in ranked:
            actual = int(mv) + MIN_VAL[pos]
            if actual > MAX_VAL[pos]:
                continue
            if actual in used:
                continue
            if combo and actual <= combo[-1]:
                continue
            combo.append(actual)
            used.add(actual)
            break
    return combo


def main():
    draws = load_draws()
    print(f"Ucitano izvucenih kombinacija: {len(draws)}")

    df_all_head = pd.read_csv(CSV_ALL, nrows=3)
    print(f"Graf svih kombinacija: {CSV_ALL}")
    print(f"  Primer: {df_all_head.values[0].tolist()} ... "
          f"{df_all_head.values[-1].tolist()}")

    n_states = 1 << NUM_QUBITS
    X_all = np.array([value_to_features(v) for v in range(n_states)])

    print(f"\n--- QNNR EstimatorQNN ({NUM_QUBITS}q, COBYLA {MAXITER} iter) ---")
    dists = []
    for pos in range(7):
        print(f"  Poz {pos+1}...", end=" ", flush=True)
        y = build_empirical(draws, pos)

        qreg = QuantumEstimatorRegressor()
        final_loss = qreg.fit(X_all, y)

        pred = qreg.predict(X_all)
        pred = pred - pred.min()
        if pred.sum() > 0:
            pred /= pred.sum()
        dists.append(pred)

        top_idx = np.argsort(pred)[::-1][:3]
        info = " | ".join(
            f"{i + MIN_VAL[pos]}:{pred[i]:.3f}" for i in top_idx)
        print(f"loss={final_loss:.6f}  top: {info}")

    combo = greedy_combo(dists)

    print(f"\n{'='*50}")
    print(f"Predikcija (QNNR-Estimator, deterministicki, seed={SEED}):")
    print(combo)
    print(f"{'='*50}")


if __name__ == "__main__":
    main()



"""
Ucitano izvucenih kombinacija: 4582
Graf svih kombinacija: /Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv
  Primer: [1, 2, 3, 4, 5, 6, 7] ... [1, 2, 3, 4, 5, 6, 9]

--- QNNR EstimatorQNN (5q, COBYLA 200 iter) ---
  Poz 1... loss=0.001069  top: 1:0.113 | 5:0.067 | 10:0.064
  Poz 2... loss=0.000805  top: 9:0.058 | 2:0.055 | 30:0.054
  Poz 3... loss=0.000497  top: 15:0.081 | 17:0.078 | 31:0.069
  Poz 4... loss=0.000476  top: 16:0.089 | 18:0.081 | 20:0.072
  Poz 5... loss=0.000644  top: 17:0.063 | 26:0.062 | 21:0.058
  Poz 6... loss=0.000850  top: 32:0.073 | 27:0.060 | 36:0.057
  Poz 7... loss=0.001262  top: 7:0.097 | 37:0.053 | 28:0.048

==================================================
Predikcija (QNNR-Estimator, deterministicki, seed=39):
[1, 9, 15, 16, 17, 32, 37]
==================================================
"""



"""
QNNR - Quantum Neural Network Regressor
(Estimator)

ZZFeatureMap enkodira vrednosti + TwoLocal ansatz (Ry+CZ).
Pauli Z^5 observable - racuna ekspektacionu vrednost kvantnog stanja
COBYLA optimizuje parametre ansatza da fituje empirijsku distribuciju
Egzaktno preko Statevector + expectation_value - deterministicki
Za svaku poziciju: 32 ulaza (moguce vrednosti) → regresor predvidja score → greedy selekcija
Sporiji od QKR jer ima iterativno treniranje (200 iter x 7 pozicija), 
ali koristi punu snagu parametrizovanog kvantnog kola.
"""
