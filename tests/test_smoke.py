import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from experiment.datasets import load_adult, load_titanic
from experiment.fusion import build_soft_voting
from experiment.preprocessing import make_pipeline
from experiment.settings import DATA_DIR


class ExperimentSmokeTests(unittest.TestCase):
    def test_dataset_dimensions_and_labels(self):
        titanic = load_titanic(DATA_DIR)
        adult = load_adult(DATA_DIR)
        self.assertEqual((len(titanic.X), titanic.X.shape[1]), (891, 9))
        self.assertEqual((len(adult.X), adult.X.shape[1]), (32537, 14))
        self.assertEqual(adult.raw_duplicates, 24)
        self.assertEqual(set(titanic.y.unique()), {0, 1})
        self.assertEqual(set(adult.y.unique()), {0, 1})

    def test_soft_voting_is_probability_average(self):
        X = pd.DataFrame({"amount": [0, 1, 2, 3, 4, 5, 6, 7], "kind": ["a", "a", "b", "b", "a", "b", "a", "b"]})
        y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
        models = {
            "logistic_regression": make_pipeline(X, LogisticRegression(), True).fit(X, y),
            "decision_tree": make_pipeline(X, DecisionTreeClassifier(max_depth=2, random_state=42), False).fit(X, y),
            "knn": make_pipeline(X, KNeighborsClassifier(n_neighbors=3), True).fit(X, y),
        }
        voter = build_soft_voting(models).fit(X, y)
        base_probabilities = np.column_stack([
            models[key].predict_proba(X)[:, 1]
            for key in ("logistic_regression", "decision_tree", "knn")
        ])
        actual = voter.predict_proba(X)[:, 1]
        np.testing.assert_allclose(actual, base_probabilities.mean(axis=1), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
