from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def column_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [col for col in X.columns if col not in numeric]
    return numeric, categorical


def make_preprocessor(X: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    """把填补、编码、标准化放进管道，每一折都只用该折训练数据拟合。"""
    numeric, categorical = column_types(X)
    transformers = []
    if numeric:
        numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        categorical_steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("categorical", Pipeline(categorical_steps), categorical))
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0,
        verbose_feature_names_out=False,
    )


def make_pipeline(X: pd.DataFrame, estimator, scale_numeric: bool) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor(X, scale_numeric=scale_numeric)),
            ("model", estimator),
        ]
    )
