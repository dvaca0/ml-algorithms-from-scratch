"""A simplified single-level BIRCH clustering (subcluster/CF-style), from scratch."""
import numpy as np


class Subcluster:
    def __init__(self, point):
        self.n = 1
        self.linear_sum = np.array(point, dtype=float)
        self.squared_sum = np.array(point, dtype=float) ** 2

    def insert(self, point):
        self.n += 1
        self.linear_sum += point
        self.squared_sum += point ** 2

    def centroid(self):
        return self.linear_sum / self.n

    def radius(self):
        return np.sqrt(np.sum(self.squared_sum / self.n - (self.linear_sum / self.n) ** 2))

    def distance(self, point):
        return np.linalg.norm(self.centroid() - point)


class Birch:
    """threshold: max radius before a point starts a new subcluster."""

    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.subclusters = []

    def fit_predict(self, X):
        for point in X:
            if not self.subclusters:
                self.subclusters.append(Subcluster(point))
                continue
            added = False
            for sc in self.subclusters:
                if sc.distance(point) <= self.threshold:
                    sc.insert(point)
                    added = True
                    break
            if not added:
                self.subclusters.append(Subcluster(point))

        labels = []
        for point in X:
            distances = [sc.distance(point) for sc in self.subclusters]
            labels.append(int(np.argmin(distances)))
        return np.array(labels)
