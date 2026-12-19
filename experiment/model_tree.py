from sklearn.tree import DecisionTreeClassifier

from .preprocessing import make_pipeline
from .settings import SEED


def build(X, dataset_key):
    estimator = DecisionTreeClassifier(random_state=SEED)
    class_weights = [None, "balanced"] if dataset_key == "creditcard" else [None]
    grid = {
        "model__max_depth": [3, 6, None],
        "model__min_samples_leaf": [1, 5],
        "model__class_weight": class_weights,
    }
    return make_pipeline(X, estimator, scale_numeric=False), grid
