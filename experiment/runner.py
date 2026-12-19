import hashlib
import json
import logging
import platform
import sys
import time
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from . import __version__
from .datasets import load_dataset
from .evaluation import best_f1_threshold, classification_metrics, confusion_counts, probability_scores
from .fusion import build_soft_voting
from .model_knn import build as build_knn
from .model_logistic import build as build_logistic
from .model_tree import build as build_tree
from .plots import save_result_plots, save_tree_importance
from .quality import inspect_raw_data
from .settings import DATA_DIR, DATASET_ORDER, MODEL_TITLES, N_JOBS, RESULTS_DIR, SEED


def configure_logging(results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "实验运行日志.txt"
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    root.addHandler(stream_handler)


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def write_environment(results_dir: Path) -> dict:
    info = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "project_version": __version__,
        "packages": {
            name: package_version(name)
            for name in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "joblib")
        },
    }
    (results_dir / "运行环境.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def save_dataset_quality(bundle, raw_path: Path, outdir: Path) -> dict:
    raw_quality = inspect_raw_data(raw_path, bundle.key, outdir)
    numeric = bundle.X.select_dtypes(include=["number"]).columns
    profiles = []
    for column in bundle.X.columns:
        series = bundle.X[column]
        row = {
            "字段": column,
            "类型": str(series.dtype),
            "缺失数": int(series.isna().sum()),
            "缺失率": float(series.isna().mean()),
            "不同值数": int(series.nunique(dropna=True)),
        }
        if column in numeric:
            values = series.dropna()
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            row["IQR界外数"] = int(((values < lower) | (values > upper)).sum())
        else:
            row["IQR界外数"] = "不适用"
        profiles.append(row)
    profile = pd.DataFrame(profiles)
    profile.to_csv(outdir / "数据概况.csv", index=False, encoding="utf-8-sig")
    class_counts = {str(k): int(v) for k, v in bundle.y.value_counts().sort_index().items()}
    quality = {
        **raw_quality,
        "model_rows": int(len(bundle.X)),
        "model_features_before_encoding": int(bundle.X.shape[1]),
        "class_counts": class_counts,
        "positive_ratio": float(bundle.y.mean()),
        "note": bundle.note,
    }
    (outdir / "数据审计.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    return quality


def split_data(X: pd.DataFrame, y: pd.Series):
    """先留出测试集，再将其余数据分成训练集和验证集。"""
    X_remaining, X_test, y_remaining, y_test = train_test_split(
        X, y, test_size=0.10, random_state=SEED, stratify=y
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_remaining,
        y_remaining,
        test_size=2 / 9,
        random_state=SEED,
        stratify=y_remaining,
    )
    return X_train, X_validation, X_test, y_train, y_validation, y_test


def tune_base_models(bundle, X_train, y_train, cv_splits: int, outdir: Path):
    """只用训练集和分层交叉验证选择三个基础模型的参数。"""
    model_builders = {
        "logistic_regression": build_logistic,
        "decision_tree": build_tree,
        "knn": build_knn,
    }
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=SEED)
    tuned_models = {}
    cv_rows = []
    param_rows = []
    for key, builder in model_builders.items():
        estimator, grid = builder(bundle.X, bundle.key)
        candidates = int(np.prod([len(values) for values in grid.values()]))
        logging.info("調參：%s，%d 組候選參數，%d 折交叉驗證", MODEL_TITLES[key], candidates, cv_splits)
        started = time.perf_counter()
        search = GridSearchCV(
            estimator=estimator,
            param_grid=grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=N_JOBS,
            refit=True,
            return_train_score=False,
            error_score="raise",
            pre_dispatch=N_JOBS,
        )
        search.fit(X_train, y_train)
        tuned_models[key] = search.best_estimator_
        cv_rows.append({
            "model_key": key,
            "model": MODEL_TITLES[key],
            "best_cv_auc": float(search.best_score_),
            "cv_auc_std": float(search.cv_results_["std_test_score"][search.best_index_]),
            "cv_splits": cv_splits,
            "candidate_count": candidates,
            "search_seconds": round(time.perf_counter() - started, 2),
        })
        param_rows.append({
            "model_key": key,
            "model": MODEL_TITLES[key],
            "best_params": json.dumps(search.best_params_, ensure_ascii=False, sort_keys=True),
            "best_cv_auc": float(search.best_score_),
        })
        logging.info("  最优 CV AUC=%.4f，参数=%s", search.best_score_, search.best_params_)
    cv_df = pd.DataFrame(cv_rows)
    params_df = pd.DataFrame(param_rows)
    cv_df.to_csv(outdir / "模型调参_交叉验证.csv", index=False, encoding="utf-8-sig")
    params_df.to_csv(outdir / "最优参数.csv", index=False, encoding="utf-8-sig")
    return tuned_models, cv_df, params_df


def nested_voting_cv(bundle, X_train, y_train, outer_splits: int, outdir: Path):
    """外层逐折评价融合流程；每折的基模型参数仅在内层训练数据中选择。"""
    builders = {
        "logistic_regression": build_logistic,
        "decision_tree": build_tree,
        "knn": build_knn,
    }
    outer_cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=SEED)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + 1)
    rows = []
    for fold, (train_index, holdout_index) in enumerate(outer_cv.split(X_train, y_train), start=1):
        X_inner_train, X_outer_holdout = X_train.iloc[train_index], X_train.iloc[holdout_index]
        y_inner_train, y_outer_holdout = y_train.iloc[train_index], y_train.iloc[holdout_index]
        selected = {}
        selected_params = {}
        for key, builder in builders.items():
            estimator, grid = builder(bundle.X, bundle.key)
            search = GridSearchCV(
                estimator=estimator, param_grid=grid, scoring="roc_auc", cv=inner_cv,
                n_jobs=N_JOBS, refit=True, error_score="raise", pre_dispatch=N_JOBS,
            )
            search.fit(X_inner_train, y_inner_train)
            selected[key] = search.best_estimator_
            selected_params[key] = search.best_params_
        voter = build_soft_voting(selected)
        voter.fit(X_inner_train, y_inner_train)
        scores = classification_metrics(y_outer_holdout, probability_scores(voter, X_outer_holdout))
        rows.append({
            "fold": fold,
            "outer_train_rows": len(train_index),
            "outer_holdout_rows": len(holdout_index),
            "inner_cv_splits": 3,
            "ROC_AUC": scores["ROC_AUC"],
            "F1": scores["F1"],
            "inner_best_params": json.dumps(selected_params, ensure_ascii=False, sort_keys=True),
        })
        logging.info("  外层第 %d/%d 折：AUC=%.4f，F1=%.4f", fold, outer_splits, scores["ROC_AUC"], scores["F1"])
    frame = pd.DataFrame(rows)
    frame.to_csv(outdir / "Voting_交叉验证各折.csv", index=False, encoding="utf-8-sig")
    return frame


def run_dataset(dataset_key: str, data_dir: Path, results_dir: Path) -> dict:
    """完整运行一个数据集，并保存质量检查、调参、预测和指标。"""
    raw_path = data_dir / f"{dataset_key}.csv"
    outdir = results_dir / dataset_key
    outdir.mkdir(parents=True, exist_ok=True)
    bundle = load_dataset(dataset_key, data_dir)
    quality = save_dataset_quality(bundle, raw_path, outdir)

    X_train, X_validation, X_test, y_train, y_validation, y_test = split_data(bundle.X, bundle.y)
    split = {
        "train": int(len(X_train)),
        "validation": int(len(X_validation)),
        "test": int(len(X_test)),
    }
    logging.info(
        "%s：样本=%d，特征(编码前)=%d，正类比例=%.3f%%，划分=%s",
        bundle.title,
        len(bundle.X),
        bundle.X.shape[1],
        bundle.y.mean() * 100,
        split,
    )

    cv_splits = 5 if dataset_key == "titanic" else 3
    tuned_models, cv_df, params_df = tune_base_models(bundle, X_train, y_train, cv_splits, outdir)
    voter = build_soft_voting(tuned_models)
    logging.info("嵌套交叉验证软投票：外层 %d 折、内层 3 折调参", cv_splits)
    cv_started = time.perf_counter()
    voter_cv = nested_voting_cv(bundle, X_train, y_train, cv_splits, outdir)
    voting_cv_row = {
        "model_key": "soft_voting",
        "model": MODEL_TITLES["soft_voting"],
        "best_cv_auc": float(voter_cv["ROC_AUC"].mean()),
        "cv_auc_std": float(voter_cv["ROC_AUC"].std(ddof=0)),
        "cv_splits": cv_splits,
        "candidate_count": 1,
        "search_seconds": round(time.perf_counter() - cv_started, 2),
    }
    cv_df = pd.concat([cv_df, pd.DataFrame([voting_cv_row])], ignore_index=True)
    cv_df.to_csv(outdir / "模型调参_交叉验证.csv", index=False, encoding="utf-8-sig")
    logging.info("訓練融合模型：三個調參後基模型的等權軟投票")
    voter.fit(X_train, y_train)

    fitted = {**tuned_models, "soft_voting": voter}
    validation_probabilities = {key: probability_scores(model, X_validation) for key, model in fitted.items()}
    test_probabilities = {key: probability_scores(model, X_test) for key, model in fitted.items()}

    validation_auc = {
        key: float(classification_metrics(y_validation, probabilities)["ROC_AUC"])
        for key, probabilities in validation_probabilities.items()
        if key != "soft_voting"
    }
    selected_best_base = max(validation_auc, key=validation_auc.get)
    pd.DataFrame([
        {"model_key": key, "model": MODEL_TITLES[key], "validation_auc": auc}
        for key, auc in validation_auc.items()
    ]).to_csv(outdir / "基础模型_验证集AUC.csv", index=False, encoding="utf-8-sig")
    voting_threshold, threshold_curve = best_f1_threshold(y_validation, validation_probabilities["soft_voting"])
    threshold_curve.to_csv(outdir / "Voting_验证集阈值搜索.csv", index=False, encoding="utf-8-sig")
    validation_prediction_frame = pd.DataFrame({
        "真实标签": y_validation.to_numpy(),
        "Voting_概率": validation_probabilities["soft_voting"],
    })
    validation_prediction_frame.to_csv(outdir / "Voting_验证集逐样本预测.csv", index=False, encoding="utf-8-sig")

    metric_rows = []
    confusion_rows = []
    for key, probabilities in test_probabilities.items():
        row = {
            "model_key": key,
            "model": MODEL_TITLES[key],
            "threshold": 0.5,
            **classification_metrics(y_test, probabilities, threshold=0.5),
        }
        metric_rows.append(row)
        confusion_rows.append({
            "model_key": key,
            "model": MODEL_TITLES[key],
            "threshold": 0.5,
            **confusion_counts(y_test, probabilities, threshold=0.5),
        })
    metrics_df = pd.DataFrame(metric_rows)
    confusion_df = pd.DataFrame(confusion_rows)
    metrics_df.to_csv(outdir / "模型指标_测试集.csv", index=False, encoding="utf-8-sig")
    confusion_df.to_csv(outdir / "混淆矩阵_测试集.csv", index=False, encoding="utf-8-sig")

    voting_default = classification_metrics(y_test, test_probabilities["soft_voting"], 0.5)
    voting_tuned = classification_metrics(y_test, test_probabilities["soft_voting"], voting_threshold)
    threshold_comparison = pd.DataFrame([
        {"split": "test", "threshold_source": "fixed", "threshold": 0.5, **voting_default},
        {"split": "test", "threshold_source": "validation argmax F1", "threshold": voting_threshold, **voting_tuned},
    ])
    threshold_comparison.to_csv(outdir / "Voting_测试集阈值对比.csv", index=False, encoding="utf-8-sig")

    selected_metrics = metrics_df.loc[metrics_df["model_key"] == selected_best_base].iloc[0]
    fusion_metrics = metrics_df.loc[metrics_df["model_key"] == "soft_voting"].iloc[0]
    fusion_comparison = {
        "selection_rule": "Validation-set ROC-AUC selected the strongest individual baseline before the test set was evaluated.",
        "best_base_model": MODEL_TITLES[selected_best_base],
        "best_base_validation_auc": validation_auc[selected_best_base],
        "best_base_test_auc": float(selected_metrics["ROC_AUC"]),
        "voting_test_auc": float(fusion_metrics["ROC_AUC"]),
        "test_auc_delta": float(fusion_metrics["ROC_AUC"] - selected_metrics["ROC_AUC"]),
        "best_base_test_f1_at_050": float(selected_metrics["F1"]),
        "voting_test_f1_at_050": float(fusion_metrics["F1"]),
        "test_f1_delta_at_050": float(fusion_metrics["F1"] - selected_metrics["F1"]),
        "voting_validation_selected_threshold": voting_threshold,
        "voting_test_f1_at_validation_threshold": voting_tuned["F1"],
    }
    (outdir / "融合前后对比.json").write_text(
        json.dumps(fusion_comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame([fusion_comparison]).to_csv(outdir / "融合前后对比.csv", index=False, encoding="utf-8-sig")

    prediction_frame = pd.DataFrame({"真实标签": y_test.to_numpy()})
    for key, probabilities in test_probabilities.items():
        prediction_frame[f"{MODEL_TITLES[key]}_概率"] = probabilities
        prediction_frame[f"{MODEL_TITLES[key]}_预测_阈值0.50"] = (probabilities >= 0.5).astype(int)
    prediction_frame["软投票 Voting_预测_验证集阈值"] = (
        test_probabilities["soft_voting"] >= voting_threshold
    ).astype(int)
    prediction_frame.to_csv(outdir / "测试集逐样本预测.csv", index=False, encoding="utf-8-sig")

    save_result_plots(
        y_test,
        test_probabilities,
        metrics_df,
        confusion_df,
        fusion_comparison,
        outdir,
        bundle.title,
    )
    importance = save_tree_importance(tuned_models["decision_tree"], outdir)

    split_info = {
        **split,
        "train_ratio": split["train"] / len(bundle.X),
        "validation_ratio": split["validation"] / len(bundle.X),
        "test_ratio": split["test"] / len(bundle.X),
        "random_state": SEED,
        "stratified": True,
    }
    summary = {
        "dataset": dataset_key,
        "title": bundle.title,
        "n_samples": int(len(bundle.X)),
        "n_features_before_encoding": int(bundle.X.shape[1]),
        "positive_ratio": float(bundle.y.mean()),
        "class_counts": quality["class_counts"],
        "split": split_info,
        "cv_splits_for_base_tuning": cv_splits,
        "test_metrics": metrics_df.to_dict("records"),
        "base_tuning_and_voting_cv_metrics": cv_df.to_dict("records"),
        "best_params": params_df[["model_key", "best_params"]].to_dict("records"),
        "fusion_comparison": fusion_comparison,
        "threshold": {
            "validation_selected_threshold": voting_threshold,
            "test_at_050": voting_default,
            "test_at_validation_selected_threshold": voting_tuned,
        },
        "top_tree_features": importance.head(10).to_dict("records"),
        "data_note": bundle.note,
        "data_quality": quality,
    }
    (outdir / "结果摘要.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("%s 测试集指标：\n%s", bundle.title, metrics_df[["model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Average_Precision"]].round(4).to_string(index=False))
    logging.info(
        "融合对比：验证集最强基线=%s；Voting 测试 AUC 差=%+.4f，默认阈值 F1 差=%+.4f；阈值=%.2f 的测试 F1=%.4f",
        MODEL_TITLES[selected_best_base],
        fusion_comparison["test_auc_delta"],
        fusion_comparison["test_f1_delta_at_050"],
        voting_threshold,
        voting_tuned["F1"],
    )
    return summary


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(project_dir: Path, results_dir: Path, dataset_keys) -> None:
    code_files = sorted((project_dir / "experiment").glob("*.py"))
    code_files += [project_dir / "run_experiment.py"]
    data_files = [project_dir / "data" / f"{key}.csv" for key in dataset_keys]
    outputs = [path for path in results_dir.rglob("*") if path.is_file() and path.name != "run_manifest.json"]
    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "project_version": __version__,
        "random_seed": SEED,
        "datasets_run": list(dataset_keys),
        "input_sha256": {str(path.relative_to(project_dir)): sha256(path) for path in code_files + data_files if path.is_file()},
        "output_sha256": {str(path.relative_to(results_dir)): sha256(path) for path in sorted(outputs)},
    }
    (results_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def run_experiment(dataset_keys, data_dir: Path = DATA_DIR, results_dir: Path = RESULTS_DIR) -> None:
    configure_logging(results_dir)
    environment = write_environment(results_dir)
    logging.info("本机全流程实验开始；Python=%s；scikit-learn=%s", environment["python"].split()[0], sklearn.__version__)
    summaries = []
    with threadpool_limits(limits=4):
        for key in dataset_keys:
            started = time.perf_counter()
            logging.info("开始数据集：%s", key)
            summary = run_dataset(key, data_dir, results_dir)
            summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
            summaries.append(summary)

    all_metrics = pd.concat(
        [pd.DataFrame(summary["test_metrics"]).assign(dataset=summary["title"]) for summary in summaries],
        ignore_index=True,
    )
    all_cv = pd.concat(
        [pd.DataFrame(summary["base_tuning_and_voting_cv_metrics"]).assign(dataset=summary["title"]) for summary in summaries],
        ignore_index=True,
    )
    all_metrics.to_csv(results_dir / "跨数据集汇总_测试集.csv", index=False, encoding="utf-8-sig")
    all_cv.to_csv(results_dir / "跨数据集汇总_训练集调参CV.csv", index=False, encoding="utf-8-sig")
    (results_dir / "全部数据集汇总.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("全部完成。结果目录：%s", results_dir)
    write_manifest(data_dir.parent, results_dir, dataset_keys)
