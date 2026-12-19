from sklearn.ensemble import VotingClassifier


def build_soft_voting(tuned_models):
    """Average the three tuned base-model positive-class probabilities equally."""
    return VotingClassifier(
        estimators=[
            ("logistic_regression", tuned_models["logistic_regression"]),
            ("decision_tree", tuned_models["decision_tree"]),
            ("knn", tuned_models["knn"]),
        ],
        voting="soft",
        weights=[1, 1, 1],
        n_jobs=1,
    )
