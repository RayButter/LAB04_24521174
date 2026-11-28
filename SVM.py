import numpy as np


class SVM:
    def __init__(self, C=100.0, epochs=8, learning_rates=0.001):
        self.C = C
        self.epochs = epochs
        self.learning_rates = learning_rates
        self.W = None
        self.b = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray):
        if len(X) == 0 or set(np.unique(y)) != {-1, 1}:
            raise ValueError("Training data must contain both labels -1 and 1.")

        self.W = np.zeros(X.shape[1], dtype=np.float32)
        self.b = 0.0
        self.input_scale = 4.0 / (255 * np.sqrt(X.shape[1]))
        rng = np.random.default_rng(42)

        for epoch in range(self.epochs):
            lr = self.learning_rates / np.sqrt(epoch + 1)

            for i in rng.permutation(len(y)):
                x_i = X[i].astype(np.float32) * self.input_scale
                margin = y[i] * (x_i @ self.W + self.b)
                self.W *= 1.0 - lr

                if margin < 1:
                    self.W += lr * self.C * y[i] * x_i
                    self.b += lr * self.C * y[i]

        return self

    def decision_function(self, X: np.ndarray):
        scores = np.empty(len(X), dtype=np.float32)
        weights = self.W * self.input_scale

        for start in range(0, len(X), 32):
            scores[start:start + 32] = X[start:start + 32] @ weights + self.b

        return scores

    def predict(self, X: np.ndarray):
        return np.where(self.decision_function(X) >= 0, 1, -1)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray):
        y_predicted = self.predict(X)
        tp = np.sum((y_true == 1) & (y_predicted == 1))
        fp = np.sum((y_true == -1) & (y_predicted == 1))
        fn = np.sum((y_true == 1) & (y_predicted == -1))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}

    def loss_fn(self, X: np.ndarray, y: np.ndarray):
        margins = y * self.decision_function(X)
        return float(0.5 * (self.W @ self.W) + self.C * np.maximum(0, 1 - margins).mean())
