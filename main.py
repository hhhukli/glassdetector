"""
项目主入口：初始化目录 -> 可选生成 CSV -> 训练 -> 推理示例
"""

import argparse

import config
from utils import build_csv_from_folders, create_demo_csv_if_empty, ensure_project_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="人脸眼镜检测项目")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["setup", "build_csv", "train", "predict"],
        default="train",
        help="运行模式: setup | build_csv | train | predict",
    )
    parser.add_argument(
        "--image",
        type=str,
        default="./data/test/sample.jpg",
        help="predict 模式下的图片相对路径",
    )
    parser.add_argument("--vis", action="store_true", help="predict 时保存可视化")
    args = parser.parse_args()

    if args.mode == "setup":
        ensure_project_dirs()
        create_demo_csv_if_empty()

    elif args.mode == "build_csv":
        ensure_project_dirs()
        build_csv_from_folders("./data/train", "./data/labels/train.csv")
        build_csv_from_folders("./data/val", "./data/labels/val.csv")

    elif args.mode == "train":
        from train import train_model

        train_model()

    elif args.mode == "predict":
        from predict import predict_single_image

        predict_single_image(args.image, save_vis=args.vis)


if __name__ == "__main__":
    main()
