import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

from main import SVM_PARAMS, get_data
from SVM import SVM


def fit_sklearn(X, y, scale):
    C = SVM_PARAMS["C"]
    model = SGDClassifier(
        loss="hinge", penalty="l2", alpha=1.0 / C,
        learning_rate="constant", eta0=C * SVM_PARAMS["learning_rates"],
        shuffle=False, random_state=42, average=False
    )
    rng = np.random.default_rng(42)

    for epoch in range(SVM_PARAMS["epochs"]):
        model.set_params(eta0=C * SVM_PARAMS["learning_rates"] / np.sqrt(epoch + 1))
        order = rng.permutation(len(y))

        for start in range(0, len(y), 32):
            indices = order[start:start + 32]
            batch = X[indices].astype(np.float32) * scale
            model.partial_fit(batch, y[indices], classes=np.array([-1, 1]))

    return model


def predict_sklearn(model, X, scale):
    predictions = np.empty(len(X), dtype=np.int8)

    for start in range(0, len(X), 32):
        batch = X[start:start + 32].astype(np.float32) * scale
        predictions[start:start + 32] = model.predict(batch)

    return predictions


if __name__ == "__main__":
    X_train, y_train = get_data("train")
    numpy_model = SVM(**SVM_PARAMS)
    numpy_model.fit(X_train, y_train)
    library_model = fit_sklearn(X_train, y_train, numpy_model.input_scale)
    del X_train, y_train

    X_test, y_test = get_data("test")
    numpy_scores = numpy_model.evaluate(X_test, y_test)
    y_predicted = predict_sklearn(library_model, X_test, numpy_model.input_scale)
    library_scores = {
        "precision": precision_score(y_test, y_predicted, pos_label=1, zero_division=0),
        "recall": recall_score(y_test, y_predicted, pos_label=1, zero_division=0),
        "f1": f1_score(y_test, y_predicted, pos_label=1, zero_division=0)
    }

    for name in numpy_scores:
        print(f"{name.capitalize()}: NumPy {numpy_scores[name]:.4f} | sklearn {library_scores[name]:.4f}")
