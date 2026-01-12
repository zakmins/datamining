import numpy as np
from collections import Counter
from multiprocessing import Pool

# =========================
# Optimized Decision Tree
# =========================
class DecisionTree:
    def __init__(self, max_depth=10, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, class_weight=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.class_weight = class_weight
        self.tree = None

    def _compute_gini(self, y):
        if len(y) == 0:
            return 0
        if self.class_weight is not None:
            classes = np.unique(y)
            total = 0
            for c in classes:
                w = self.class_weight.get(c, 1)
                p = np.sum(y == c) * w / np.sum([np.sum(y == cls) * self.class_weight.get(cls, 1) for cls in classes])
                total += p**2
            return 1 - total
        else:
            proportions = np.bincount(y) / len(y)
            return 1 - np.sum([p**2 for p in proportions if p > 0])

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        if self.max_features is None:
            features = range(n_features)
        else:
            features = np.random.choice(n_features, self.max_features, replace=False)

        best_feat, best_thresh = None, None
        best_gini = float("inf")

        for feat_idx in features:
            thresholds = np.unique(X[:, feat_idx])
            for thresh in thresholds:
                left_mask = X[:, feat_idx] <= thresh
                right_mask = ~left_mask

                if np.sum(left_mask) < self.min_samples_leaf or np.sum(right_mask) < self.min_samples_leaf:
                    continue

                gini_left = self._compute_gini(y[left_mask])
                gini_right = self._compute_gini(y[right_mask])
                weighted_gini = (np.sum(left_mask) * gini_left + np.sum(right_mask) * gini_right) / n_samples

                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feat = feat_idx
                    best_thresh = thresh

        return best_feat, best_thresh

    def _build_tree(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(np.unique(y)) == 1:
            return Counter(y).most_common(1)[0][0]

        feat, thresh = self._best_split(X, y)
        if feat is None:
            return Counter(y).most_common(1)[0][0]

        left_mask = X[:, feat] <= thresh
        right_mask = ~left_mask

        return {
            "feature": feat,
            "threshold": thresh,
            "left": self._build_tree(X[left_mask], y[left_mask], depth + 1),
            "right": self._build_tree(X[right_mask], y[right_mask], depth + 1)
        }

    def fit(self, X, y):
        self.tree = self._build_tree(X, y, 0)

    def _predict_one(self, x, node):
        if not isinstance(node, dict):
            return node
        if x[node["feature"]] <= node["threshold"]:
            return self._predict_one(x, node["left"])
        else:
            return self._predict_one(x, node["right"])

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree) for x in X])


# =========================
# Optimized Random Forest
# =========================
class RandomForest:
    def __init__(self, n_trees=10, max_depth=10, min_samples_split=2,
                 min_samples_leaf=1, max_features=None, class_weight=None, n_jobs=1):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.class_weight = class_weight
        self.n_jobs = n_jobs
        self.trees = []

    def _fit_tree(self, args):
        X, y = args
        n_samples = len(X)
        indices = np.random.choice(n_samples, n_samples, replace=True)
        tree = DecisionTree(max_depth=self.max_depth,
                            min_samples_split=self.min_samples_split,
                            min_samples_leaf=self.min_samples_leaf,
                            max_features=self.max_features,
                            class_weight=self.class_weight)
        tree.fit(X[indices], y[indices])
        return tree

    def fit(self, X, y):
        if self.n_jobs == 1:
            self.trees = [self._fit_tree((X, y)) for _ in range(self.n_trees)]
        else:
            with Pool(self.n_jobs) as pool:
                self.trees = pool.map(self._fit_tree, [(X, y)] * self.n_trees)

    def predict(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        return np.array([Counter(tree_preds[:, i]).most_common(1)[0][0] for i in range(X.shape[0])])


# =========================
# Optimized K-Nearest Neighbors
# =========================
class KNN:
    def __init__(self, k=3, weights='uniform', p=2):
        self.k = k
        self.weights = weights
        self.p = p

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def _distance(self, x):
        if self.p == 2:
            dist = np.sqrt(np.sum((self.X_train - x)**2, axis=1))
        else:
            dist = np.sum(np.abs(self.X_train - x)**self.p, axis=1)**(1/self.p)
        return dist

    def _predict_one(self, x):
        distances = self._distance(x)
        idx = np.argsort(distances)[:self.k]
        labels = self.y_train[idx]

        if self.weights == 'distance':
            weights = 1 / (distances[idx] + 1e-6)
            weighted_counts = {}
            for lbl, w in zip(labels, weights):
                weighted_counts[lbl] = weighted_counts.get(lbl, 0) + w
            return max(weighted_counts, key=weighted_counts.get)
        else:
            return Counter(labels).most_common(1)[0][0]

    def predict(self, X):
        return np.array([self._predict_one(x) for x in X])
