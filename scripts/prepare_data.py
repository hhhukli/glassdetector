"""
数据准备脚本：从文件夹结构批量生成 train/val 的 CSV 标签文件。

使用方式（在项目根目录执行）:
    python scripts/prepare_data.py
"""

import sys
from pathlib import Path

# 将项目根目录加入路径，便于导入上级模块
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils import build_csv_from_folders, ensure_project_dirs


def main() -> None:
    ensure_project_dirs()
    build_csv_from_folders("./data/train", "./data/labels/train.csv")
    build_csv_from_folders("./data/val", "./data/labels/val.csv")
    print("数据标签准备完成。请确认 CSV 中的路径与图片文件一致。")


if __name__ == "__main__":
    main()
