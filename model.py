"""
卷积神经网络（CNN）模型定义：适合初学者理解的经典结构。
"""

from typing import Optional

import torch
import torch.nn as nn


class GlassesCNN(nn.Module):
    """
    自定义 CNN，用于人脸眼镜二分类。

    张量维度变化示意（输入 batch_size=B, 3通道, 128x128）：
        输入:     [B, 3, 128, 128]
        Conv1+Pool: [B, 32, 64, 64]
        Conv2+Pool: [B, 64, 32, 32]
        Conv3+Pool: [B, 128, 16, 16]
        Flatten:  [B, 128*16*16]
        FC:       [B, 2]  -> 两个类别的 logits（未归一化分数）
    """

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()

        # ---------- 卷积块 1 ----------
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),   # 批归一化：稳定每层输入分布，加速训练
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 128 -> 64
        )

        # ---------- 卷积块 2 ----------
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64 -> 32
        )

        # ---------- 卷积块 3 ----------
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 -> 16
        )

        # 全连接分类头
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),  # 随机丢弃部分神经元，进一步防止过拟合
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.classifier(x)
        return x


def build_model(num_classes: int = 2, device: Optional[torch.device] = None) -> GlassesCNN:
    """创建自定义 CNN 模型并移动到指定设备（CPU / CUDA）。"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GlassesCNN(num_classes=num_classes)
    return model.to(device)


def _get_pretrained_model(model_name: str, num_classes: int):
    """
    从 torchvision 加载预训练模型，替换分类头为二分类。
    模型权重会自动从 PyTorch 官方源下载（首次需联网）。
    """
    import torchvision.models as models

    # 模型名称 -> (构造函数, 分类头属性名, 分类头输入特征数)
    registry = {
        "resnet18":           (models.resnet18,           "fc",         512),
        "resnet34":           (models.resnet34,           "fc",         512),
        "resnet50":           (models.resnet50,           "fc",         2048),
        "mobilenet_v3_small": (models.mobilenet_v3_small, "classifier", 1024),
        "mobilenet_v3_large": (models.mobilenet_v3_large, "classifier", 1280),
    }

    if model_name not in registry:
        raise ValueError(
            f"不支持的模型: {model_name}，可选: {list(registry.keys())}"
        )

    builder, head_attr, in_features = registry[model_name]

    # 加载预训练权重（weights='IMAGENET1K_V1' 在较新版本中可用）
    try:
        model = builder(weights="IMAGENET1K_V1")
    except TypeError:
        # 旧版 torchvision 兼容
        model = builder(pretrained=True)

    # 替换分类头
    head = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    setattr(model, head_attr, head)

    return model


def build_pretrained_model(
    model_name: str = "resnet18",
    num_classes: int = 2,
    freeze_backbone: bool = True,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    构建迁移学习模型。

    参数:
        model_name: 预训练模型名称
        num_classes: 分类数量
        freeze_backbone: 是否冻结主干（只训练分类头）
        device: 运行设备

    返回:
        加载了预训练权重的模型
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = _get_pretrained_model(model_name, num_classes)

    if freeze_backbone:
        # 冻结所有层，只让分类头可训练
        for param in model.parameters():
            param.requires_grad = False

        # 解冻分类头
        head_attr = {
            "resnet18": "fc",
            "resnet34": "fc",
            "resnet50": "fc",
            "mobilenet_v3_small": "classifier",
            "mobilenet_v3_large": "classifier",
        }[model_name]
        head = getattr(model, head_attr)
        for param in head.parameters():
            param.requires_grad = True

        trainable_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        total_params = sum(p.numel() for p in model.parameters())
        print(
            f"[迁移学习] 主干已冻结，仅训练分类头 | "
            f"可训练参数: {trainable_params:,} / 总参数: {total_params:,}"
        )

    return model.to(device)


def build_model_auto(
    num_classes: int = 2,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    根据 config.py 自动选择模型：
    - PRETRAINED_MODEL_NAME="custom" -> 使用自带的 GlassesCNN
    - 其他 -> 使用对应的预训练模型
    """
    from config import FREEZE_BACKBONE, PRETRAINED_MODEL_NAME

    if PRETRAINED_MODEL_NAME is None or PRETRAINED_MODEL_NAME == "custom":
        print("[模型] 使用自定义 CNN")
        return build_model(num_classes=num_classes, device=device)
    else:
        print(f"[模型] 使用预训练模型: {PRETRAINED_MODEL_NAME}")
        return build_pretrained_model(
            model_name=PRETRAINED_MODEL_NAME,
            num_classes=num_classes,
            freeze_backbone=FREEZE_BACKBONE,
            device=device,
        )
