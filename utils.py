"""
工具函数：目录初始化、从文件夹生成 CSV 标签文件等
"""

import os
from pathlib import Path
from typing import Optional

import pandas as pd


def ensure_project_dirs() -> None:
    """创建项目运行所需的相对路径目录。"""
    dirs = [
        "./data/train",
        "./data/val",
        "./data/test",
        "./data/labels",
        "./models",
        "./outputs/logs",
        "./outputs/visualizations",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("项目目录已就绪。")


def build_csv_from_folders(
    root_dir: str,
    output_csv: str,
    class_folders: Optional[dict] = None,
) -> pd.DataFrame:
    """
    从「按类别分文件夹」的结构自动生成 CSV。

    期望目录结构示例:
        ./data/train/
            no_glasses/   -> label 0
            glasses/      -> label 1

    参数:
        root_dir: 图像根目录（相对路径）
        output_csv: 输出 CSV 相对路径
        class_folders: 子文件夹名 -> 标签 的映射
    """
    if class_folders is None:
        class_folders = {"no_glasses": 0, "glasses": 1}

    rows = []
    root = Path(root_dir)
    for folder_name, label in class_folders.items():
        folder_path = root / folder_name
        if not folder_path.exists():
            continue
        for img_path in folder_path.rglob("*"):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                # CSV 中存相对于 image_root 的路径
                rel = str(Path(folder_name) / img_path.name)
                rows.append({"image_path": rel, "label": label})

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"已生成 {output_csv}，共 {len(df)} 条记录。")
    return df


def create_demo_csv_if_empty() -> None:
    """
    若尚无标签文件，生成示例 CSV（需用户自行放入图片）。
    便于首次运行项目时理解格式。
    """
    train_csv = "./data/labels/train.csv"
    val_csv = "./data/labels/val.csv"

    if os.path.isfile(train_csv) and os.path.isfile(val_csv):
        print("标签 CSV 已存在，跳过示例生成。")
        return

    ensure_project_dirs()

    demo_train = pd.DataFrame({
        "image_path": ["no_glasses/example1.jpg", "glasses/example2.jpg"],
        "label": [0, 1],
    })
    demo_val = pd.DataFrame({
        "image_path": ["no_glasses/example3.jpg", "glasses/example4.jpg"],
        "label": [0, 1],
    })

    demo_train.to_csv(train_csv, index=False)
    demo_val.to_csv(val_csv, index=False)
    print("已创建示例 train.csv / val.csv，请按格式替换为真实数据路径。")
