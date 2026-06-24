"""
数据管道模块：Pandas 读 CSV + 自定义 Dataset + DataLoader
"""

import os
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def get_train_transforms(image_size: int = 128) -> transforms.Compose:
    """
    训练集变换：在基础预处理之外加入数据增强，减轻过拟合。

    数据增强的目的：
    - 随机水平翻转：人脸左右对称，增加样本多样性
    - 轻微旋转：模拟拍摄角度变化
    - 亮度/对比度抖动：模拟不同光照条件
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),  # PIL -> Tensor，形状 [C, H, W]，像素缩放到 [0, 1]
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms(image_size: int = 128) -> transforms.Compose:
    """验证/测试集：不做随机增强，保证评估结果可复现。"""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class GlassesDataset(Dataset):
    """
    自定义 PyTorch Dataset。

    CSV 格式要求（列名固定）：
        image_path, label
    - image_path: 相对于 image_root 的路径，或 CSV 中写明的相对路径
    - label: 0（不戴眼镜）或 1（戴眼镜）
    """

    def __init__(
        self,
        csv_path: str,
        image_root: str = ".",
        transform: Optional[Callable] = None,
    ) -> None:
        super().__init__()
        self.image_root = image_root
        self.transform = transform

        # 使用 Pandas 读取标签表（作业要求）
        self.df = pd.read_csv(csv_path)
        required_cols = {"image_path", "label"}
        if not required_cols.issubset(self.df.columns):
            raise ValueError(f"CSV 必须包含列: {required_cols}")

        # 用 NumPy 缓存标签，便于快速索引
        self.labels = self.df["label"].values.astype(np.int64)
        self.image_paths = self.df["image_path"].values

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rel_path = str(self.image_paths[idx])
        full_path = os.path.join(self.image_root, rel_path)

        # 使用 PIL 读取 RGB 图像（也可改用 cv2，见 load_image_opencv）
        image = Image.open(full_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label


def load_image_opencv(path: str) -> Image.Image:
    """
    可选：用 OpenCV 读取再转 PIL（BGR -> RGB）。
    演示作业要求的 OpenCV 使用方式。
    """
    import cv2

    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def create_dataloaders(
    train_csv: str,
    val_csv: str,
    train_root: str,
    val_root: str,
    batch_size: int = 32,
    image_size: int = 128,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """
    构建训练集与验证集的 DataLoader。

    DataLoader 作用：按 Batch 打乱/顺序取样，并支持多线程预取（num_workers）。
    """
    train_dataset = GlassesDataset(
        csv_path=train_csv,
        image_root=train_root,
        transform=get_train_transforms(image_size),
    )
    val_dataset = GlassesDataset(
        csv_path=val_csv,
        image_root=val_root,
        transform=get_val_transforms(image_size),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,   # 训练时打乱，有利于 SGD 收敛
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader
