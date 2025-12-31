import numpy as np

class DBSCAN:
    def __init__(self, eps, min_samples):
        self.eps = eps  
        self.min_samples = min_samples 
        self.labels = None  

    def fit(self, X):
        self.labels = np.zeros(X.shape[0])  
        cluster_id = 0  

        for i in range(X.shape[0]):
            if self.labels[i] != 0:
                continue 

           
            neighbors = self.find_neighbors(X, i)

            if len(neighbors) < self.min_samples:
                self.labels[i] = -1  
            else:
                cluster_id += 1
                self.grow_cluster(X, i, neighbors, cluster_id)

    def find_neighbors(self, X, i):
        neighbors = []
        for j in range(X.shape[0]):
            if np.linalg.norm(X[i] - X[j]) < self.eps:
                neighbors.append(j)
        return neighbors

    def grow_cluster(self, X, i, neighbors, cluster_id):
        self.labels[i] = cluster_id  
        queue = neighbors

        while queue:
            j = queue.pop()
            if self.labels[j] == -1:
                self.labels[j] = cluster_id
            elif self.labels[j] == 0:
                self.labels[j] = cluster_id
                new_neighbors = self.find_neighbors(X, j)
                if len(new_neighbors) >= self.min_samples:
                    queue.extend(new_neighbors)