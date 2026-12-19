from sklearn.neighbors import KNeighborsClassifier

from .preprocessing import make_pipeline


def build(X, dataset_key):
    estimator = KNeighborsClassifier(n_jobs=1)
    grid = {"model__n_neighbors": [5, 15], "model__weights": ["uniform", "distance"]}
    return make_pipeline(X, estimator, scale_numeric=True), grid
