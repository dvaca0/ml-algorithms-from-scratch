"""CART decision tree (classification via Gini, regression via MSE), from scratch."""


def _is_numeric_list(values):
    return all(isinstance(v, (float, int)) for v in values)


def gini_impurity(labels):
    if not labels:
        return 0.0
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    n = len(labels)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


def mse(labels):
    if not labels:
        return 0.0
    mean = sum(labels) / len(labels)
    return sum((y - mean) ** 2 for y in labels) / len(labels)


def _partition(X, y, feature_index, threshold):
    left_X, left_y, right_X, right_y = [], [], [], []
    for xi, yi in zip(X, y):
        if xi[feature_index] <= threshold:
            left_X.append(xi)
            left_y.append(yi)
        else:
            right_X.append(xi)
            right_y.append(yi)
    return left_X, left_y, right_X, right_y


def _possible_splits(column_values):
    uniq = sorted(set(column_values))
    return [(uniq[i] + uniq[i + 1]) / 2.0 for i in range(len(uniq) - 1)]


def _best_split(X, y, task):
    n_features = len(X[0])
    best = (None, None, None, None, None, None, None)
    base_score = gini_impurity(y) if task == "classification" else mse(y)

    for fi in range(n_features):
        col = [row[fi] for row in X]
        if not _is_numeric_list(col):
            continue
        for thr in _possible_splits(col):
            lX, ly, rX, ry = _partition(X, y, fi, thr)
            if not ly or not ry:
                continue
            score_left = gini_impurity(ly) if task == "classification" else mse(ly)
            score_right = gini_impurity(ry) if task == "classification" else mse(ry)
            n = len(y)
            weighted = (len(ly) * score_left + len(ry) * score_right) / n
            improvement = base_score - weighted
            if best[0] is None or improvement > best[2]:
                best = (fi, thr, improvement, lX, ly, rX, ry)
    return best


def _leaf_value(labels, task):
    if not labels:
        return None
    if task == "classification":
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        return max(counts.items(), key=lambda x: x[1])[0]
    return sum(labels) / len(labels)


class Node:
    def __init__(self, depth=0):
        self.depth = depth
        self.feature_index = None
        self.threshold = None
        self.left = None
        self.right = None
        self.is_leaf = False
        self.prediction = None
        self.n_samples = 0


class DecisionTree:
    def __init__(self, task="classification", max_depth=5, min_samples_split=2):
        assert task in ("classification", "regression")
        self.task = task
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def fit(self, X, y):
        self.root = self._build(X, list(y), depth=0)
        return self

    def _build(self, X, y, depth):
        node = Node(depth=depth)
        node.n_samples = len(y)
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            node.is_leaf = True
            node.prediction = _leaf_value(y, self.task)
            return node

        fi, thr, improvement, lX, ly, rX, ry = _best_split(X, y, self.task)
        if fi is None or improvement is None or improvement <= 0:
            node.is_leaf = True
            node.prediction = _leaf_value(y, self.task)
            return node

        node.feature_index, node.threshold = fi, thr
        node.left = self._build(lX, ly, depth + 1)
        node.right = self._build(rX, ry, depth + 1)
        return node

    def predict_one(self, x):
        node = self.root
        while not node.is_leaf:
            node = node.left if x[node.feature_index] <= node.threshold else node.right
        return node.prediction

    def predict(self, X):
        return [self.predict_one(x) for x in X]

    def print_tree(self, node=None, feature_names=None, spacing=""):
        node = node or self.root
        if node.is_leaf:
            print(f"{spacing}Leaf (n={node.n_samples}) -> {node.prediction}")
            return
        fname = f"f{node.feature_index}" if feature_names is None else feature_names[node.feature_index]
        print(f"{spacing}if {fname} <= {node.threshold!r} (n={node.n_samples})")
        print(f"{spacing}--> True:")
        self.print_tree(node.left, feature_names, spacing + "    ")
        print(f"{spacing}--> False:")
        self.print_tree(node.right, feature_names, spacing + "    ")
