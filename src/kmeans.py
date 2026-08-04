"""K-Means clustering, from scratch (NumPy only)."""
import numpy as np


class KMeans:
    def __init__(self, k=3, max_iterations=100, seed=None):
        self.k = k
        self.max_iterations = max_iterations
        self.rng = np.random.default_rng(seed)

    def fit_predict(self, X):
        n_samples = X.shape[0]
        initial_idx = self.rng.choice(n_samples, self.k, replace=False)
        centroids = X[initial_idx].copy()

        for _ in range(self.max_iterations):
            distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
            assignments = np.argmin(distances, axis=1)

            new_centroids = centroids.copy()
            for i in range(self.k):
                if np.any(assignments == i):
                    new_centroids[i] = X[assignments == i].mean(axis=0)

            if np.allclose(new_centroids, centroids):
                break
            centroids = new_centroids

        self.centroids_ = centroids
        return assignments
