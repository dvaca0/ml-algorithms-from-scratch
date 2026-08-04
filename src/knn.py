"""K-Nearest Neighbors, from scratch (NumPy only)."""
import numpy as np
from collections import Counter


class KNN:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        return self

    def _distance(self, p1, p2):
        return np.sqrt(np.sum((p1 - p2) ** 2))

    def predict(self, X):
        predictions = []
        for point in X:
            distances = [self._distance(point, x) for x in self.X_train]
            k_indices = np.argsort(distances)[: self.k]
            k_nearest_labels = [self.y_train[i] for i in k_indices]
            predictions.append(Counter(k_nearest_labels).most_common(1)[0][0])
        return predictions
