"""DBSCAN density-based clustering, from scratch (NumPy only)."""
import numpy as np


class DBSCAN:
    def __init__(self, eps, min_samples):
        self.eps = eps
        self.min_samples = min_samples

    def _distance(self, p1, p2):
        return np.sqrt(np.sum((p1 - p2) ** 2))

    def _region_query(self, data, point_idx):
        return [i for i in range(len(data)) if self._distance(data[point_idx], data[i]) <= self.eps]

    def _expand_cluster(self, data, labels, point_idx, cluster_id, neighbors):
        labels[point_idx] = cluster_id
        i = 0
        while i < len(neighbors):
            n_idx = neighbors[i]
            if labels[n_idx] == -1:
                labels[n_idx] = cluster_id
            elif labels[n_idx] == 0:
                labels[n_idx] = cluster_id
                new_neighbors = self._region_query(data, n_idx)
                if len(new_neighbors) >= self.min_samples:
                    neighbors += new_neighbors
            i += 1

    def fit_predict(self, data):
        num_points = len(data)
        labels = [0] * num_points  # 0 = unvisited, -1 = noise, >0 = cluster id
        cluster_id = 0

        for point_idx in range(num_points):
            if labels[point_idx] != 0:
                continue
            neighbors = self._region_query(data, point_idx)
            if len(neighbors) < self.min_samples:
                labels[point_idx] = -1
            else:
                cluster_id += 1
                self._expand_cluster(data, labels, point_idx, cluster_id, neighbors)

        return np.array(labels)
