"""Runs every algorithm in src/ against the Iris dataset (or a Viterbi toy
example, which isn't Iris-shaped) and writes a comparison table to
results/benchmark.md — accuracy/R^2 and wall-clock time per algorithm.

Usage: python benchmark.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.birch import Birch
from src.cart import DecisionTree
from src.dbscan import DBSCAN
from src.kmeans import KMeans
from src.knn import KNN
from src.linear_regression import LinearRegression
from src.one_r import discretize, one_r
from src.viterbi import viterbi

RESULTS_DIR = Path(__file__).parent / "results"
DATA_PATH = Path(__file__).parent / "data" / "iris.csv"


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def load_iris():
    df = pd.read_csv(DATA_PATH)
    return df


def train_test_split(X, y, test_fraction=0.2, seed=42):
    rng = np.random.default_rng(seed)
    n = len(X)
    test_size = int(n * test_fraction)
    idx = rng.permutation(n)
    test_idx, train_idx = idx[:test_size], idx[test_size:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def accuracy(y_true, y_pred):
    return float(np.mean(np.array(y_true) == np.array(y_pred)))


def run_classification_benchmarks(df):
    rows = []
    feature_cols = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
    X = df[feature_cols].values
    y = df["Species"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    def run_knn():
        model = KNN(k=5).fit(X_train, y_train)
        return accuracy(y_test, model.predict(X_test))

    acc, elapsed = timed(run_knn)
    rows.append(("KNN (k=5)", "classification", f"{acc:.1%}", f"{elapsed*1000:.1f} ms"))

    def run_cart():
        tree = DecisionTree(task="classification", max_depth=5).fit(X_train.tolist(), y_train.tolist())
        return accuracy(y_test, tree.predict(X_test.tolist()))

    acc, elapsed = timed(run_cart)
    rows.append(("CART (max_depth=5)", "classification", f"{acc:.1%}", f"{elapsed*1000:.1f} ms"))

    def run_one_r():
        disc, _ = discretize(df, feature_cols, num_bins=4)
        disc["Species"] = df["Species"]
        best_attr, rules, errors = one_r(disc, "Species")
        return 1 - errors / len(df), best_attr

    (acc, best_attr), elapsed = timed(run_one_r)
    rows.append((f"OneR (best attr: {best_attr})", "classification", f"{acc:.1%}", f"{elapsed*1000:.1f} ms"))

    return rows


def run_clustering_benchmarks(df):
    rows = []
    feature_cols = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
    X = df[feature_cols].values
    true_species = df["Species"].values
    n_true_clusters = len(set(true_species))

    def cluster_purity(labels):
        purity_sum = 0
        for cluster_id in set(labels):
            members = true_species[labels == cluster_id]
            if len(members) == 0:
                continue
            _, counts = np.unique(members, return_counts=True)
            purity_sum += counts.max()
        return purity_sum / len(labels)

    def run_kmeans():
        labels = KMeans(k=n_true_clusters, seed=42).fit_predict(X)
        return cluster_purity(labels)

    purity, elapsed = timed(run_kmeans)
    rows.append(("K-Means (k=3)", "clustering purity", f"{purity:.1%}", f"{elapsed*1000:.1f} ms"))

    def run_dbscan():
        labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(X)
        return cluster_purity(labels)

    purity, elapsed = timed(run_dbscan)
    rows.append(("DBSCAN (eps=0.5)", "clustering purity", f"{purity:.1%}", f"{elapsed*1000:.1f} ms"))

    def run_birch():
        labels = Birch(threshold=0.8).fit_predict(X)
        return cluster_purity(labels), len(set(labels))

    (purity, n_clusters), elapsed = timed(run_birch)
    rows.append((f"BIRCH (threshold=0.8, {n_clusters} clusters)", "clustering purity", f"{purity:.1%}", f"{elapsed*1000:.1f} ms"))

    return rows


def run_regression_benchmark(df):
    feature_cols = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm"]
    X = df[feature_cols].values
    y = df["PetalWidthCm"].values

    def run():
        model = LinearRegression().fit(X, y)
        return model.score(X, y)

    r2, elapsed = timed(run)
    return [("Linear Regression (predict PetalWidthCm)", "R^2", f"{r2:.3f}", f"{elapsed*1000:.1f} ms")]


def run_viterbi_demo():
    """Classic HMM toy example: infer whether it was Rainy/Sunny from a sequence
    of activities (Walk/Shop/Clean) someone reports doing each day."""
    states = ["Rainy", "Sunny"]
    observations_list = ["Walk", "Shop", "Clean"]
    obs_index = {name: i for i, name in enumerate(observations_list)}

    initial_probs = np.array([0.6, 0.4])
    transition_matrix = np.array([[0.7, 0.3], [0.4, 0.6]])
    emission_matrix = np.array([[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]])

    sequence = ["Walk", "Shop", "Clean", "Clean", "Walk"]
    path, probability, _ = viterbi(states, sequence, initial_probs, transition_matrix, emission_matrix, obs_index)
    return sequence, path, probability


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    df = load_iris()

    all_rows = []
    all_rows += run_classification_benchmarks(df)
    all_rows += run_clustering_benchmarks(df)
    all_rows += run_regression_benchmark(df)

    sequence, path, probability = run_viterbi_demo()

    lines = ["# Benchmark results\n", "All runs on the Iris dataset (150 samples), single-threaded, pure Python/NumPy — no scikit-learn.\n"]
    lines.append("| Algorithm | Metric | Score | Time |")
    lines.append("|---|---|---|---|")
    for name, metric, score, elapsed in all_rows:
        lines.append(f"| {name} | {metric} | {score} | {elapsed} |")
        print(f"{name:45s} {metric:20s} {score:>8s}  ({elapsed})")

    lines.append("\n## Viterbi (HMM decoding, not Iris-based)\n")
    lines.append(f"Observed sequence: {' -> '.join(sequence)}")
    lines.append(f"\nMost likely weather: {' -> '.join(path)}")
    lines.append(f"\nPath probability: {probability:.6f}")
    print(f"\nViterbi: {' -> '.join(sequence)}  =>  {' -> '.join(path)}  (p={probability:.6f})")

    (RESULTS_DIR / "benchmark.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {RESULTS_DIR / 'benchmark.md'}")


if __name__ == "__main__":
    main()
