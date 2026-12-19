from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .settings import SEED


@dataclass
class DatasetBundle:
    key: str
    title: str
    X: pd.DataFrame
    y: pd.Series
    target_name: str
    positive_label: str
    raw_rows: int
    raw_duplicates: int
    note: str


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"找不到数据文件：{path}")
    return pd.read_csv(path, low_memory=False)


def load_titanic(data_dir: Path) -> DatasetBundle:
    df = _read_csv(data_dir / "titanic.csv")
    required = {"Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Titanic 数据缺少字段：{sorted(missing)}")
    duplicates = int(df.duplicated().sum())

    X = df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]].copy()
    X["Cabin_known"] = df["Cabin"].notna().astype(int)
    X["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    X = X.drop(columns="Cabin")
    X["Sex"] = X["Sex"].str.strip()
    X["Embarked"] = X["Embarked"].str.strip()
    y = df["Survived"].astype(int).rename("Survived")
    return DatasetBundle(
        key="titanic",
        title="Titanic 生存预测",
        X=X,
        y=y,
        target_name="Survived",
        positive_label="生还",
        raw_rows=len(df),
        raw_duplicates=duplicates,
        note="891 名乘客；Age、Embarked 的缺失值在训练折内填补；Cabin 转为是否有客舱特征；构造 FamilySize。",
    )


def load_adult(data_dir: Path) -> DatasetBundle:
    df = _read_csv(data_dir / "adult.csv")
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()
    df = df.replace({"?": np.nan, "": np.nan})
    required = {
        "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
        "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
        "hours-per-week", "native-country", "income",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Adult 数据缺少字段：{sorted(missing)}")
    df = df.dropna(subset=["income"]).copy()
    duplicates = int(df.duplicated().sum())
    raw_rows = len(df)
    # Exact duplicate rows would otherwise appear on both sides of a random split.
    df = df.drop_duplicates().copy()

    target = df["income"].astype(str).str.replace(".", "", regex=False)
    y = (target == ">50K").astype(int).rename("income")
    X = df.drop(columns=["income", "fnlwgt", "education"]).copy()
    X["capital_net"] = X["capital-gain"] - X["capital-loss"]
    X["has_capital_gain"] = (X["capital-gain"] > 0).astype(int)
    categorical = X.select_dtypes(exclude=["number", "bool"]).columns
    for col in categorical:
        X[col] = X[col].astype(object)

    return DatasetBundle(
        key="adult",
        title="Adult 年收入分类",
        X=X,
        y=y,
        target_name="income",
        positive_label="年收入 >50K",
        raw_rows=raw_rows,
        raw_duplicates=duplicates,
        note=(f"原始 {raw_rows:,} 条记录，删除 {duplicates} 条完全重复记录后保留 {len(df):,} 条；"
              "'?' 作为缺失值；fnlwgt 与重复文本学历字段不入模；类别编码和缺失填补在训练折内完成。"),
    )


def load_creditcard(data_dir: Path, normal_sample_size: int = 60_000) -> DatasetBundle:
    """保留去重后的全部欺诈并抽取正常交易；时间只表示相对首笔交易。"""
    df = _read_csv(data_dir / "creditcard.csv")
    required = {"Time", "Amount", "Class", *(f"V{i}" for i in range(1, 29))}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"信用卡数据缺少字段：{sorted(missing)}")
    raw_rows = len(df)
    raw_fraud = int((df["Class"] == 1).sum())
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates()

    fraud = df.loc[df["Class"] == 1]
    normal = df.loc[df["Class"] == 0]
    if len(normal) < normal_sample_size:
        raise ValueError(f"去重后正常交易仅 {len(normal)} 条，少于要求抽样数 {normal_sample_size}。")
    sampled_normal = normal.sample(n=normal_sample_size, random_state=SEED)
    sampled = pd.concat([fraud, sampled_normal])
    sampled = sampled.sample(frac=1.0, random_state=SEED)

    X = sampled.drop(columns=["Class"]).copy()
    X["hour"] = np.floor(X["Time"] / 3600).astype(int) % 24
    X["Amount_log"] = np.log1p(X["Amount"].clip(lower=0))
    X = X.drop(columns=["Time", "Amount"])
    y = sampled["Class"].astype(int).rename("Class")
    note = (
        f"原始 {raw_rows:,} 笔交易、欺诈 {raw_fraud} 笔；删除 {duplicate_count:,} 条完全重复记录后，"
        f"保留全部 {len(fraud)} 笔欺诈交易与随机抽取的 {normal_sample_size:,} 笔正常交易，"
        f"实验样本共 {len(sampled):,} 笔。该样本为类别抽样数据，不代表原始业务发生率；"
        "Time 是距首笔交易的秒数，所构造的 hour 是相对小时，不代表实际钟表时间。"
    )
    return DatasetBundle(
        key="creditcard",
        title="信用卡欺诈检测",
        X=X,
        y=y,
        target_name="Class",
        positive_label="欺诈",
        raw_rows=raw_rows,
        raw_duplicates=duplicate_count,
        note=note,
    )


def load_dataset(key: str, data_dir: Path) -> DatasetBundle:
    loaders = {"titanic": load_titanic, "adult": load_adult, "creditcard": load_creditcard}
    try:
        return loaders[key](data_dir)
    except KeyError as exc:
        raise ValueError(f"未知数据集：{key}") from exc
