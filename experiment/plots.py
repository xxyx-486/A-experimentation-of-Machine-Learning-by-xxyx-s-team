from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from .settings import MODEL_TITLES

COLORS = ["#247BA0", "#F25F5C", "#70C1B3", "#50514F"]
RESULT_PLOTS = (
    "01_测试集指标对比.png",
    "02_混淆矩阵.png",
    "03_ROC曲线.png",
    "04_PR曲线.png",
    "05_融合前后对比.png",
)


def configure_plot_style() -> None:
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 160


def save_result_plots(
    y_test,
    predictions: dict,
    metrics_df: pd.DataFrame,
    confusion_df: pd.DataFrame,
    fusion_comparison: dict,
    outdir: Path,
    title: str,
) -> None:
    """为每个数据集保存五张以模型结果为中心的核心图。"""
    outdir.mkdir(parents=True, exist_ok=True)
    for old_plot in outdir.glob("*.png"):
        old_plot.unlink()
    configure_plot_style()
    model_keys = list(predictions)
    y_true = np.asarray(y_test)

    display = metrics_df.set_index("model")[
        ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Average_Precision"]
    ]
    fig, ax = plt.subplots(figsize=(12, 5))
    display.plot(kind="bar", ax=ax, color=COLORS)
    ax.set(ylim=(0, 1.05), ylabel="指标值", title=f"{title}：测试集四模型指标对比")
    ax.tick_params(axis="x", rotation=12)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / RESULT_PLOTS[0])
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    confusion_rows = confusion_df.set_index("model_key")
    for ax, key in zip(axes.ravel(), model_keys):
        predicted = (np.asarray(predictions[key]) >= 0.5).astype(int)
        matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
        ax.imshow(matrix, cmap="Blues")
        for (row, col), value in np.ndenumerate(matrix):
            color = "white" if value > matrix.max() / 2 else "black"
            ax.text(col, row, f"{value:,}", ha="center", va="center", color=color)
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xlabel="预测类别",
            ylabel="实际类别",
            title=MODEL_TITLES[key],
        )
        ax.set_xticklabels(["负类", "正类"])
        ax.set_yticklabels(["负类", "正类"])
        recorded = confusion_rows.loc[key]
        recorded_matrix = np.array(
            [[recorded["TN"], recorded["FP"]], [recorded["FN"], recorded["TP"]]]
        ).astype(int)
        if not np.array_equal(matrix, recorded_matrix):
            raise ValueError(f"{title} {MODEL_TITLES[key]} 混淆矩阵与表格不一致")
    fig.suptitle(f"{title}：测试集混淆矩阵（统一阈值 0.50）")
    fig.tight_layout()
    fig.savefig(outdir / RESULT_PLOTS[1])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for key, color in zip(model_keys, COLORS):
        fpr, tpr, _ = roc_curve(y_true, predictions[key])
        auc = metrics_df.loc[metrics_df["model_key"] == key, "ROC_AUC"].iloc[0]
        ax.plot(fpr, tpr, color=color, label=f"{MODEL_TITLES[key]} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="随机分类")
    ax.set(xlabel="假正率 FPR", ylabel="真正率 TPR", title=f"{title}：ROC 曲线")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(outdir / RESULT_PLOTS[2])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for key, color in zip(model_keys, COLORS):
        precision, recall, _ = precision_recall_curve(y_true, predictions[key])
        ap = metrics_df.loc[metrics_df["model_key"] == key, "Average_Precision"].iloc[0]
        ax.plot(recall, precision, color=color, label=f"{MODEL_TITLES[key]} (AP={ap:.3f})")
    ax.set(xlabel="召回率 Recall", ylabel="精确率 Precision", title=f"{title}：PR 曲线")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(outdir / RESULT_PLOTS[3])
    plt.close(fig)

    base_name = fusion_comparison["best_base_model"]
    comparison = pd.DataFrame(
        {
            "ROC-AUC": [
                fusion_comparison["best_base_test_auc"],
                fusion_comparison["voting_test_auc"],
            ],
            "F1（阈值0.50）": [
                fusion_comparison["best_base_test_f1_at_050"],
                fusion_comparison["voting_test_f1_at_050"],
            ],
        },
        index=[base_name, "软投票 Voting"],
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    comparison.plot(kind="bar", ax=ax, color=[COLORS[0], COLORS[2]])
    ax.set(ylim=(0, 1.15), ylabel="指标值", title=f"{title}：单体模型与融合模型对比")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="比较指标")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", padding=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / RESULT_PLOTS[4])
    plt.close(fig)


def save_tree_importance(tree_pipeline, outdir: Path) -> pd.DataFrame:
    """保存特征重要性表；主展示图片只保留模型结果图。"""
    names = tree_pipeline.named_steps["preprocess"].get_feature_names_out()
    importances = tree_pipeline.named_steps["model"].feature_importances_
    frame = pd.DataFrame({"feature": names, "importance": importances}).sort_values(
        "importance", ascending=False
    )
    frame.to_csv(outdir / "决策树特征重要性.csv", index=False, encoding="utf-8-sig")
    return frame
