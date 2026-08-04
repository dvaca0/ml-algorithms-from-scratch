# Benchmark results

All runs on the Iris dataset (150 samples), single-threaded, pure Python/NumPy — no scikit-learn.

| Algorithm | Metric | Score | Time |
|---|---|---|---|
| KNN (k=5) | classification | 96.7% | 16.9 ms |
| CART (max_depth=5) | classification | 93.3% | 5.8 ms |
| OneR (best attr: PetalLengthCm) | classification | 85.3% | 13.3 ms |
| K-Means (k=3) | clustering purity | 88.7% | 1.6 ms |
| DBSCAN (eps=0.5) | clustering purity | 68.7% | 111.5 ms |
| BIRCH (threshold=0.8, 14 clusters) | clustering purity | 94.7% | 19.9 ms |
| Linear Regression (predict PetalWidthCm) | R^2 | 0.938 | 0.3 ms |

## Viterbi (HMM decoding, not Iris-based)

Observed sequence: Walk -> Shop -> Clean -> Clean -> Walk

Most likely weather: Sunny -> Rainy -> Rainy -> Rainy -> Sunny

Path probability: 0.000847