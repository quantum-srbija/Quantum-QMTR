"""
QMTR - Quantum Multi-Timescale Regression
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import random
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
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
LAMBDA_REG = 0.01
WINDOW_SIZES = [20, 50, 100, 200, 500]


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


def build_window_empirical(draws, pos, window):
    n_states = 1 << NUM_QUBITS
    recent = draws[-window:]
    freq = np.zeros(n_states)
    for row in recent:
        v = int(row[pos]) - MIN_VAL[pos]
        if v >= n_states:
            v = v % n_states
        freq[v] += 1
    total = freq.sum()
    if total > 0:
        freq /= total
    return freq


def value_to_features(v):
    theta = v * np.pi / 31.0
    return np.array([theta * (k + 1) for k in range(NUM_QUBITS)])


def compute_quantum_kernel():
    n_states = 1 << NUM_QUBITS
    fmap = ZZFeatureMap(feature_dimension=NUM_QUBITS, reps=1)

    statevectors = []
    for v in range(n_states):
        feat = value_to_features(v)
        circ = fmap.assign_parameters(feat)
        sv = Statevector.from_instruction(circ)
        statevectors.append(sv)

    K = np.zeros((n_states, n_states))
    for i in range(n_states):
        for j in range(i, n_states):
            fid = abs(statevectors[i].inner(statevectors[j])) ** 2
            K[i, j] = fid
            K[j, i] = fid

    return K


def kernel_ridge(K, y, lam=LAMBDA_REG):
    n = K.shape[0]
    alpha = np.linalg.solve(K + lam * np.eye(n), y)
    return K @ alpha


def multi_timescale_regression(K, draws, pos):
    y_all = build_empirical(draws, pos)
    pred_all = kernel_ridge(K, y_all)

    window_preds = []
    for w in WINDOW_SIZES:
        y_w = build_window_empirical(draws, pos, w)
        p_w = kernel_ridge(K, y_w)
        window_preds.append(p_w)

    all_preds = [pred_all] + window_preds
    S = np.column_stack(all_preds)

    w_meta = np.linalg.solve(
        S.T @ S + LAMBDA_REG * np.eye(S.shape[1]), S.T @ y_all)
    w_meta = np.maximum(w_meta, 0)
    if w_meta.sum() > 0:
        w_meta /= w_meta.sum()

    combined = S @ w_meta
    return combined, w_meta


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

    print(f"\n--- Kvantni kernel (ZZFeatureMap, {NUM_QUBITS}q, reps=1) ---")
    K = compute_quantum_kernel()
    print(f"  Kernel matrica: {K.shape}, rang: {np.linalg.matrix_rank(K)}")

    scale_names = ["SVE"] + [f"W{w}" for w in WINDOW_SIZES]

    print(f"\n--- QMTR po pozicijama (skale: {scale_names}) ---")
    dists = []
    for pos in range(7):
        combined, weights = multi_timescale_regression(K, draws, pos)
        combined = combined - combined.min()
        if combined.sum() > 0:
            combined /= combined.sum()
        dists.append(combined)

        w_str = ", ".join(f"{n}:{w:.2f}"
                          for n, w in zip(scale_names, weights))
        top_idx = np.argsort(combined)[::-1][:3]
        info = " | ".join(
            f"{i + MIN_VAL[pos]}:{combined[i]:.3f}" for i in top_idx)
        print(f"  Poz {pos+1}: [{w_str}]  {info}")

    combo = greedy_combo(dists)

    print(f"\n{'='*50}")
    print(f"Predikcija (QMTR, deterministicki, seed={SEED}):")
    print(combo)
    print(f"{'='*50}")


if __name__ == "__main__":
    main()


"""
Ucitano izvucenih kombinacija: 4582
Graf svih kombinacija: /Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv
  Primer: [1, 2, 3, 4, 5, 6, 7] ... [1, 2, 3, 4, 5, 6, 9]

--- Kvantni kernel (ZZFeatureMap, 5q, reps=1) ---
  Kernel matrica: (32, 32), rang: 32

--- QMTR po pozicijama (skale: ['SVE', 'W20', 'W50', 'W100', 'W200', 'W500']) ---
  Poz 1: [SVE:0.31, W20:0.12, W50:0.00, W100:0.09, W200:0.24, W500:0.24]  1:0.160 | 3:0.146 | 2:0.145
  Poz 2: [SVE:0.36, W20:0.00, W50:0.00, W100:0.17, W200:0.20, W500:0.27]  8:0.105 | 5:0.085 | 7:0.073
  Poz 3: [SVE:0.42, W20:0.00, W50:0.01, W100:0.09, W200:0.16, W500:0.32]  11:0.077 | 12:0.064 | 13:0.064
  Poz 4: [SVE:0.43, W20:0.00, W50:0.02, W100:0.07, W200:0.15, W500:0.32]  18:0.067 | 21:0.066 | 25:0.064
  Poz 5: [SVE:0.32, W20:0.04, W50:0.04, W100:0.14, W200:0.20, W500:0.26]  27:0.074 | 22:0.064 | 23:0.062
  Poz 6: [SVE:0.34, W20:0.02, W50:0.06, W100:0.10, W200:0.21, W500:0.27]  33:0.091 | 35:0.089 | 34:0.087
  Poz 7: [SVE:0.31, W20:0.08, W50:0.08, W100:0.08, W200:0.17, W500:0.27]  7:0.177 | 38:0.146 | 37:0.138

==================================================
Predikcija (QMTR, deterministicki, seed=39):
[1, 8, 11, 18, 27, 33, 38]
==================================================
"""


"""
QMTR - Quantum Multi-Timescale Regression

Isti kvantni kernel (ZZFeatureMap, fidelity, 5 qubita)
6 vremenskih skala istovremeno: sva izvlacenja + prozori od 20, 50, 100, 200, 500
Svaka skala daje kernel ridge predikciju nad svojom distribucijom
Meta-regresor uci optimalne tezine za svaku skalu po poziciji
Pokazuje koja vremenska skala dominira za svaku poziciju - neke pozicije prate recentni trend, neke dugorocnu statistiku
Za razliku od QWLSR (q_38) koji koristi jednu decay krivulju, ovaj kombinuje diskretne prozore
Deterministicki, brz
"""
