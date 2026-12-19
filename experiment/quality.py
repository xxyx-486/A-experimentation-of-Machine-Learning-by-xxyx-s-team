from pathlib import Path

import numpy as np
import pandas as pd


def inspect_raw_data(path: Path, dataset_key: str, outdir: Path) -> dict:
    df = pd.read_csv(path, low_memory=False)
    if dataset_key == "adult":
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].astype(str).str.strip()
        df = df.replace({"?": np.nan, "": np.nan})
    rows = []
    for col in df.columns:
        rows.append({
            "字段": col,
            "类型": str(df[col].dtype),
            "缺失数": int(df[col].isna().sum()),
            "缺失率": float(df[col].isna().mean()),
            "不同值数": int(df[col].nunique()),
        })
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(outdir / "数据质量_字段.csv", index=False, encoding="utf-8-sig")

    numeric = df.select_dtypes(include=["number"])
    outliers = []
    for col in numeric.columns:
        values = numeric[col].dropna()
        if len(values) == 0:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers.append({
            "字段": col,
            "Q1": float(q1),
            "Q3": float(q3),
            "IQR": float(iqr),
            "下界": float(lower),
            "上界": float(upper),
            "界外数量": int(((values < lower) | (values > upper)).sum()),
            "说明": "统计界外不等于错误，未自动删除；IQR=0时尤其需要结合业务判断",
        })
    pd.DataFrame(outliers).to_csv(outdir / "数据质量_IQR异常值.csv", index=False, encoding="utf-8-sig")
    return {
        "raw_rows": int(len(df)),
        "raw_columns": int(len(df.columns)),
        "raw_duplicates": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_by_column": {str(col): int(count) for col, count in df.isna().sum().items() if count},
    }
