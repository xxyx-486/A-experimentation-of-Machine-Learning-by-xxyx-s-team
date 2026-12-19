from sklearn.linear_model import LogisticRegression

from .preprocessing import make_pipeline
from .settings import SEED


def build(X, dataset_key):
    estimator = LogisticRegression(max_iter=3000, solver="liblinear", random_state=SEED)
    class_weights = [None, "balanced"] if dataset_key == "creditcard" else [None]
    grid = {"model__C": [0.1, 1.0, 10.0], "model__class_weight": class_weights}
    return make_pipeline(X, estimator, scale_numeric=True), grid
