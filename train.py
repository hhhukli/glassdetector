"""
训练与验证流程：标准 Epoch 循环 + 指标记录 + 模型保存
"""

import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

import config
from dataset import create_dataloaders
from model import build_model_auto


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """单个 Epoch 的训练阶段。"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="训练中", leave=False):
        # images: [B, 3, H, W], labels: [B]
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)  # [B, num_classes]

        # CrossEntropyLoss 内部会对 logits 做 softmax，并与整数标签比较
        # 适用于多类/二类分类（标签为 0, 1, ...）
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """验证阶段：关闭梯度计算，节省显存并加速。"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="验证中", leave=False):
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_acc: float,
    history: Dict,
) -> None:
    """保存完整检查点（含模型架构信息，便于推理时正确重建模型）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc,
            "history": history,
            # 以下信息用于推理时重建模型
            "model_name": config.PRETRAINED_MODEL_NAME,
            "num_classes": config.NUM_CLASSES,
            "freeze_backbone": config.FREEZE_BACKBONE,
        },
        path,
    )


def train_model() -> Dict:
    """
    主训练入口：构建数据、模型、损失与优化器，循环训练并保存最佳权重。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    train_loader, val_loader = create_dataloaders(
        train_csv=config.TRAIN_CSV,
        val_csv=config.VAL_CSV,
        train_root=config.TRAIN_IMAGE_ROOT,
        val_root=config.VAL_IMAGE_ROOT,
        batch_size=config.BATCH_SIZE,
        image_size=config.IMAGE_SIZE,
        num_workers=config.NUM_WORKERS,
    )

    model = build_model_auto(num_classes=config.NUM_CLASSES, device=device)

    # nn.CrossEntropyLoss：二分类时输出层为 2 个神经元，标签为 0/1
    criterion = nn.CrossEntropyLoss()

    # 优化器：如果冻结主干，对分类头用较大学习率
    if config.FREEZE_BACKBONE and config.PRETRAINED_MODEL_NAME != "custom":
        # 只对分类头优化（主干已冻结）
        optimizer = Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.CLASSIFIER_LR,
        )
    else:
        optimizer = Adam(model.parameters(), lr=config.LEARNING_RATE)

    # 学习率调度器：验证 loss 不下降时自动降低学习率
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = 0.0
    os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)

    print("=" * 60)
    print("开始训练 — 人脸眼镜二分类（迁移学习）")
    print(f"模型: {config.PRETRAINED_MODEL_NAME}")
    print(f"Batch Size: {config.BATCH_SIZE} | LR: {config.LEARNING_RATE} | Epochs: {config.EPOCHS}")
    print(f"冻结主干: {config.FREEZE_BACKBONE}")
    print("=" * 60)

    for epoch in range(1, config.EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # 学习率调度
        scheduler.step(val_loss)

        print(
            f"Epoch [{epoch:02d}/{config.EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.2e}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                config.BEST_MODEL_PATH,
                model,
                optimizer,
                epoch,
                val_acc,
                history,
            )
            print(f"  -> 验证准确率提升，已保存最佳模型至 {config.BEST_MODEL_PATH}")

    print("=" * 60)
    print(f"训练完成。最佳验证准确率: {best_val_acc:.4f}")
    print("=" * 60)

    # 将训练曲线数据保存为 CSV（再次使用 Pandas，符合作业要求）
    import pandas as pd

    os.makedirs(config.LOG_DIR, exist_ok=True)
    log_df = pd.DataFrame(history)
    log_df.index.name = "epoch"
    log_path = os.path.join(config.LOG_DIR, "training_history.csv")
    log_df.to_csv(log_path)
    print(f"训练日志已保存: {log_path}")

    return history


if __name__ == "__main__":
    train_model()
