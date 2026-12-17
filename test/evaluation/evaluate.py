"""正式恢复测试入口：固定 L506、Mayo2020。"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.io import read_json, resolve_path
from tools.evaluation import evaluate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/evaluation/cooper.json")
    parser.add_argument("--dataset", nargs="+", required=True,
                        choices=("L506", "Mayo2020", "all"),
                        help="指定一个或多个正式数据集；all串行运行这两组")
    parser.add_argument("--resume", action="store_true", help="以已保存的患者/剂量结果为单位续跑")
    args = parser.parse_args()
    config = read_json(resolve_path(args.config))
    manifest = read_json(resolve_path(config["manifest"]))
    datasets = ["L506", "Mayo2020"] if "all" in args.dataset else args.dataset
    for dataset in dict.fromkeys(datasets):
        evaluate_dataset(config, manifest, dataset, args.resume)


if __name__ == "__main__":
    main()
