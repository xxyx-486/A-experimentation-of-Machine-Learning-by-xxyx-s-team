import argparse

from experiment.runner import run_experiment
from experiment.settings import DATASET_ORDER, PROJECT_DIR


def main():
    parser = argparse.ArgumentParser(description="三数据集、三基础模型与软投票融合的完整实验")
    parser.add_argument(
        "--dataset",
        choices=["all", *DATASET_ORDER],
        default="all",
        help="指定一个数据集运行，默认运行全部三个数据集",
    )
    args = parser.parse_args()
    selected = DATASET_ORDER if args.dataset == "all" else (args.dataset,)
    if args.dataset == "all":
        run_experiment(selected)
    else:
        run_experiment(selected, results_dir=PROJECT_DIR / "results_single")


if __name__ == "__main__":
    main()
