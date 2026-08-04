# ML Algorithms From Scratch

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/dependencies-NumPy%20%2B%20pandas%20only-lightgrey)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Seven classic machine learning algorithms implemented from first principles — no
`scikit-learn`, no black boxes. Every model is NumPy/pandas only, benchmarked
against each other on the same dataset with real accuracy and timing numbers.

## Why this exists

It's easy to call `KNeighborsClassifier()` without knowing what happens inside.
This repo is the opposite: each algorithm is written out explicitly — the distance
loop in KNN, the Gini-impurity split search in CART, the forward pass and
backpointer reconstruction in Viterbi — so the mechanics are the point, not the
result.

## Benchmark results

Run on the Iris dataset (150 samples), single-threaded, no vectorized library
shortcuts beyond raw NumPy:

| Algorithm | Metric | Score | Time |
|---|---|---|---|
| KNN (k=5) | classification accuracy | 96.7% | 16.9 ms |
| CART (max_depth=5) | classification accuracy | 93.3% | 5.8 ms |
| OneR (best attr: PetalLengthCm) | classification accuracy | 85.3% | 13.3 ms |
| K-Means (k=3) | clustering purity | 88.7% | 1.6 ms |
| DBSCAN (eps=0.5) | clustering purity | 68.7% | 111.5 ms |
| BIRCH (threshold=0.8, 14 clusters) | clustering purity | 94.7% | 19.9 ms |
| Linear Regression (predict PetalWidthCm) | R² | 0.938 | 0.3 ms |

*(Clustering "purity" = fraction of points whose cluster matches the majority true
species in that cluster — an sensible proxy since Iris species labels aren't given
to the clustering algorithms.)*

**Viterbi** (a Hidden Markov Model decoding problem, not Iris-shaped): given the
observed sequence `Walk -> Shop -> Clean -> Clean -> Walk`, the most likely
underlying weather sequence is `Sunny -> Rainy -> Rainy -> Rainy -> Sunny`
(path probability 0.000847).

Re-run it yourself: `python benchmark.py` regenerates this table into
`results/benchmark.md`.

## What's implemented

| File | Algorithm | Category |
|---|---|---|
| `src/knn.py` | K-Nearest Neighbors | Classification |
| `src/cart.py` | CART decision tree (Gini / MSE splits) | Classification & regression |
| `src/one_r.py` | OneR (single-attribute rule baseline) | Classification |
| `src/kmeans.py` | K-Means | Clustering |
| `src/dbscan.py` | DBSCAN | Density-based clustering |
| `src/birch.py` | BIRCH (simplified, single-level) | Clustering |
| `src/linear_regression.py` | Multiple linear regression (normal equation) | Regression |
| `src/viterbi.py` | Viterbi algorithm | HMM sequence decoding |

## Quick start

```bash
git clone https://github.com/TheBlackDie901/ml-algorithms-from-scratch.git
cd ml-algorithms-from-scratch
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

python benchmark.py
```

Each module in `src/` is also usable standalone — e.g.:

```python
from src.knn import KNN
model = KNN(k=5).fit(X_train, y_train)
predictions = model.predict(X_test)
```

## Known limitations

- These implementations favor readability over performance — none of them
  vectorize as aggressively as scikit-learn's Cython/C internals (see DBSCAN's
  111ms vs. K-Means' 1.6ms above: the from-scratch neighbor search is O(n²)).
- BIRCH here is a simplified single-level version (subclusters only, no CF-tree
  hierarchy) — enough to demonstrate the idea, not a full BIRCH implementation.
- No cross-validation — the classification/regression numbers above are a single
  80/20 split (seeded, reproducible), not averaged over folds.

## Roadmap

- [ ] Add k-fold cross-validation to the classification/regression benchmarks
- [ ] Compare each from-scratch implementation against its scikit-learn
      equivalent on the same split, side by side
- [ ] Full CF-tree BIRCH implementation

## License

MIT — see [LICENSE](LICENSE).
