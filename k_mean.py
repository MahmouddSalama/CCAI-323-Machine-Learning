import numpy as np



class KMeans:
    def __init__(self, n_clusters, max_iterations=100):
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations

    def fit(self, X):
        self.centroids = X[np.random.choice(X.shape[0], self.n_clusters, replace=False)]
        
        for iteration in range(self.max_iterations):
            labels = self.assign_clusters(X)
            new_centroids = self.compute_centroids(X, labels)
            if np.all(self.centroids == new_centroids):
                break
            
            self.centroids = new_centroids
        
        self.labels = labels

    def assign_clusters(self, X):
        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
        return np.argmin(distances, axis=1)

    def compute_centroids(self, X, labels):
        new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(self.n_clusters)])
        return new_centroids
