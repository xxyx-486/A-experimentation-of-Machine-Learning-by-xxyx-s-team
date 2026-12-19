import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from experiment.settings import DATASET_ORDER, MODEL_TITLES, PROJECT_DIR, RESULTS_DIR


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    expected_models = set(MODEL_TITLES)
    checks = []
    for key in DATASET_ORDER:
        folder = RESULTS_DIR / key
        summary = json.loads((folder / "结果摘要.json").read_text(encoding="utf-8"))
        metrics = pd.read_csv(folder / "模型指标_测试集.csv")
        predictions = pd.read_csv(folder / "测试集逐样本预测.csv")
        confusion = pd.read_csv(folder / "混淆矩阵_测试集.csv")
        cv = pd.read_csv(folder / "模型调参_交叉验证.csv")

        assert set(metrics["model_key"]) == expected_models, f"{key}: 不是预期的四个模型"
        assert len(cv) == 4 and set(cv["model_key"]) == expected_models, f"{key}: CV 口径错误"
        assert len(predictions) == summary["split"]["test"], f"{key}: 测试样本数不一致"
        numeric = metrics.select_dtypes(include=["number"]).to_numpy()
        assert np.isfinite(numeric).all(), f"{key}: 指标含 NaN/Inf"
        assert ((metrics[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Average_Precision"]] >= 0).all().all())
        assert ((metrics[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Average_Precision"]] <= 1).all().all())
        assert int(confusion[["TN", "FP", "FN", "TP"]].to_numpy().sum()) == len(predictions) * 4

        base_probability_columns = [f"{MODEL_TITLES[key]}_概率" for key in ("logistic_regression", "decision_tree", "knn")]
        voting_probability_column = f"{MODEL_TITLES['soft_voting']}_概率"
        reconstructed = predictions[base_probability_columns].mean(axis=1).to_numpy()
        np.testing.assert_allclose(predictions[voting_probability_column].to_numpy(), reconstructed, atol=1e-12)

        y_true = predictions["真实标签"].to_numpy()
        for _, row in metrics.iterrows():
            probability_column = f"{row['model']}_概率"
            probability = predictions[probability_column].to_numpy()
            predicted = (probability >= 0.5).astype(int)
            np.testing.assert_allclose(row["ROC_AUC"], roc_auc_score(y_true, probability), atol=1e-10)
            np.testing.assert_allclose(row["Average_Precision"], average_precision_score(y_true, probability), atol=1e-10)
            np.testing.assert_allclose(row["F1"], f1_score(y_true, predicted), atol=1e-10)
            np.testing.assert_allclose(row["Precision"], precision_score(y_true, predicted, zero_division=0), atol=1e-10)
            np.testing.assert_allclose(row["Recall"], recall_score(y_true, predicted, zero_division=0), atol=1e-10)

        expected_images = {
            "01_测试集指标对比.png",
            "02_混淆矩阵.png",
            "03_ROC曲线.png",
            "04_PR曲线.png",
            "05_融合前后对比.png",
        }
        images = {image.name: image for image in folder.glob("*.png")}
        assert set(images) == expected_images and all(
            image.stat().st_size > 0 for image in images.values()
        ), f"{key}: 结果图应为连续编号的五张核心图"
        checks.append({"dataset": key, "test_rows": len(predictions), "models": len(metrics), "images": len(images)})

    manifest = json.loads((RESULTS_DIR / "run_manifest.json").read_text(encoding="utf-8"))
    for relative, expected_hash in manifest["input_sha256"].items():
        assert sha256(PROJECT_DIR / relative) == expected_hash, f"输入哈希变化：{relative}"
    for relative, expected_hash in manifest["output_sha256"].items():
        assert sha256(RESULTS_DIR / relative) == expected_hash, f"输出哈希变化：{relative}"

    print(json.dumps({"status": "PASS", "datasets": checks, "input_hashes": len(manifest["input_sha256"]), "output_hashes": len(manifest["output_sha256"])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
