# Clustering Algorithms — KMeans and DBSCAN

**Project**: Simple implementations of K-Means and DBSCAN clustering algorithms with a demonstration notebook.

**Files**
- **Source:** [k_mean.py](k_mean.py) — contains `KMeans` implementation.
- **Source:** [dbScan.py](dbScan.py) — contains `DBSCAN` implementation.
- **Demo:** [notebook.ipynb](notebook.ipynb) — example usage, datasets, evaluation metrics, and plotting.

**Overview**
This repository provides minimal, educational implementations of two clustering algorithms:
- `KMeans`: classical Lloyd-style k-means with random centroid initialization and iterative centroid updates.
- `DBSCAN`: density-based clustering using a radius (`eps`) and `min_samples` to identify core points and noise.

Both implementations are intentionally simple and suitable for learning, experimentation, and small datasets. They are not optimized for large-scale production use.

**Requirements**
- Python 3.8+
- numpy
- matplotlib (for notebook plotting)
- scikit-learn (used only in the notebook for data generators and evaluation metrics)

Install dependencies (recommended into a virtual environment):

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib scikit-learn
```

**API / Usage**
KMeans (in [k_mean.py](k_mean.py))
- Class: `KMeans(n_clusters, max_iterations=100)`
  - `fit(X)`: Train the model on a 2D-array `X` of shape (n_samples, n_features).
  - After `fit`, attributes available: `centroids` (array shape `(n_clusters, n_features)`) and `labels` (array shape `(n_samples,)`).

Example:

```python
from k_mean import KMeans
import numpy as np

X = np.random.randn(100, 2)
km = KMeans(n_clusters=3, max_iterations=300)
km.fit(X)
print(km.labels)        # cluster index per sample
print(km.centroids)     # learned centroids
```

Notes on `KMeans` implementation:
- Centroids are initialized by sampling `n_clusters` distinct points from `X` (no fixed random seed).
- Convergence check uses exact array equality (`np.all(self.centroids == new_centroids)`), which can be brittle for floats; a tolerance-based check is recommended.
- If any cluster receives zero points during an iteration, `compute_centroids` will attempt to take the mean of an empty slice and may produce `nan` centroids.
- Complexity per iteration: O(n_samples * n_clusters * n_features).

DBSCAN (in [dbScan.py](dbScan.py))
- Class: `DBSCAN(eps, min_samples)`
  - `fit(X)`: Run DBSCAN on dataset `X` (array shape `(n_samples, n_features)`).
  - After `fit`, attribute `labels` is available: `-1` indicates noise; positive integers (1,2,...) indicate cluster ids.

Example:

```python
from dbScan import DBSCAN
import numpy as np

X = np.random.randn(200, 2)
db = DBSCAN(eps=0.5, min_samples=5)
db.fit(X)
print(db.labels)
```

Notes on `DBSCAN` implementation:
- Uses Euclidean distance via `np.linalg.norm` and considers neighbors where `distance < eps` (strictly less).
- Labels are initialized to `0`; core/cluster labels start at `1`; noise points are labeled `-1`.
- The neighbor search is O(n^2); the implementation uses a naive loop over all points.
- No index structures (kd-tree/ball-tree) or vectorized neighbor queries are used.

**Demonstration Notebook** ([notebook.ipynb](notebook.ipynb))
- The notebook imports `KMeans` and `DBSCAN` and demonstrates clustering on synthetic datasets generated with scikit-learn:
  - `make_blobs`, `make_moons`, and `make_circles`.
- It defines two helper functions (note exact names): `pipline` and `pipline2` (both spelled "pipline") that:
  - Fit a model (`model.fit(x)`).
  - Compute evaluation metrics: `f1_score` (weighted), `normalized_mutual_info_score`, `adjusted_rand_score`.
  - Plot the clusters (and centroids for KMeans).
- Example cells run `KMeans` on multiple datasets and `DBSCAN` with different `eps`/`min_samples` settings.

How to run the notebook:

```bash
# Install jupyter if you don't have it
pip install jupyter
jupyter notebook notebook.ipynb
```

**Evaluation & Visualization**
- The notebook uses scikit-learn's metrics to compare predicted labels to ground-truth labels (since synthetic datasets provide labels).
- For `KMeans`, the notebook plots cluster assignments and overlays centroids with a red `x` marker.
- For `DBSCAN`, the notebook plots points colored by `model.labels`; noise (`-1`) will typically appear as a distinct color.

**Limitations & Suggested Improvements**
- Add input validation and helpful error messages for wrong-shaped arrays.
- Add deterministic behavior via a `random_state` parameter to `KMeans` centroid initialization.
- Use tolerance-based centroid convergence (e.g., max centroid shift < tol) instead of exact equality.
- Handle empty clusters in `KMeans` by reinitializing centroids or choosing nearest points.
- Optimize DBSCAN neighbor search using spatial indexes (KDTree or BallTree) or vectorized operations.
- Add unit tests and small CLI examples for scripted runs.

**Suggested Quick Experiments**
- Compare both algorithms on `make_blobs`, `make_moons`, and `make_circles` in the notebook using different parameters.
- Try varying `eps` and `min_samples` for DBSCAN to see sensitivity to density thresholds.
- Seed the numpy RNG before calling `KMeans` to get reproducible results: `np.random.seed(42)`.

**License & Attribution**
This repository contains minimal educational code. Use and adapt for learning and experimentation.

---

If you want, I can:
- Add a `requirements.txt` file.
- Add a short runner script `run_demo.py` that executes the notebook steps programmatically.
- Add unit tests for both algorithms.

