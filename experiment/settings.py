from pathlib import Path

SEED = 42
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
CV_SPLITS_SMALL = 5
CV_SPLITS_LARGE = 3
N_JOBS = 2

DATASET_ORDER = ("titanic", "adult", "creditcard")
DATASET_TITLES = {
    "titanic": "Titanic 生存预测",
    "adult": "Adult 年收入分类",
    "creditcard": "信用卡欺诈检测",
}

MODEL_TITLES = {
    "logistic_regression": "逻辑回归",
    "decision_tree": "决策树",
    "knn": "KNN",
    "soft_voting": "软投票 Voting",
}
