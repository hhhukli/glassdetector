"""
推理与可视化：单张图片预测 + 可选结果展示
"""

import os
from typing import Dict, Tuple

import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "KaiTi"]
plt.rcParams["axes.unicode_minus"] = False

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

import config
from model import GlassesCNN, build_model_auto


def get_inference_transform(image_size: int | None = None) -> transforms.Compose:
    if image_size is None:
        image_size = config.IMAGE_SIZE
    """推理时与验证集保持一致的预处理（无随机增强）。"""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.NORMALIZE_MEAN,
            std=config.NORMALIZE_STD,
        ),
    ])


def load_trained_model(
    checkpoint_path: str = config.BEST_MODEL_PATH,
    device: torch.device | None = None,
) -> Tuple[nn.Module, torch.device]:
    """
    从检查点加载模型权重。
    自动识别是预训练模型还是自定义 CNN，并重建正确的模型架构。
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"未找到模型文件: {checkpoint_path}，请先运行训练。"
        )

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # 从检查点读取模型配置（向后兼容旧版检查点）
    model_name = checkpoint.get("model_name", "custom")
    num_classes = checkpoint.get("num_classes", config.NUM_CLASSES)

    if model_name is None or model_name == "custom":
        print(f"[加载] 使用自定义 CNN（检查点: {checkpoint_path}）")
        model = GlassesCNN(num_classes=num_classes)
    else:
        print(f"[加载] 使用预训练模型 {model_name}（检查点: {checkpoint_path}）")
        from model import build_pretrained_model
        # 推理时不需要冻结，全部加载权重
        model = build_pretrained_model(
            model_name=model_name,
            num_classes=num_classes,
            freeze_backbone=False,
            device=device,
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, device


def predict_single_image(
    image_path: str,
    checkpoint_path: str = config.BEST_MODEL_PATH,
    save_vis: bool = False,
) -> Dict:
    """
    对单张未知图片进行预测。

    参数:
        image_path: 图片相对路径（如 './data/test/sample.jpg'）
        checkpoint_path: 模型权重路径
        save_vis: 是否保存带预测文字的可视化图

    返回:
        包含 predicted_class, class_name, probabilities 的字典
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, device = load_trained_model(checkpoint_path, device)

    transform = get_inference_transform(config.IMAGE_SIZE)
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)  # [1, 3, H, W]

    with torch.no_grad():
        logits = model(tensor)  # [1, 2]
        # softmax 将 logits 转为概率，且两类概率之和为 1
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    pred_class = int(np.argmax(probs))
    result = {
        "image_path": image_path,
        "predicted_class": pred_class,
        "class_name": config.CLASS_NAMES[pred_class],
        "prob_no_glasses": float(probs[0]),
        "prob_glasses": float(probs[1]),
    }

    print("-" * 40)
    print(f"图片路径: {image_path}")
    print(f"预测结果: {result['class_name']} (类别 ID: {pred_class})")
    print(f"概率 — 不戴眼镜: {probs[0]:.4f} | 戴眼镜: {probs[1]:.4f}")
    print("-" * 40)

    if save_vis:
        _visualize_prediction(image, result)

    return result


def _visualize_prediction(pil_image: Image.Image, result: Dict) -> None:
    """将原图与预测文字绘制后保存到 outputs/visualizations。"""
    os.makedirs(config.VIS_DIR, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.imshow(pil_image)
    ax.axis("off")
    title = (
        f"预测: {result['class_name']}\n"
        f"戴眼镜概率: {result['prob_glasses']:.2%}"
    )
    ax.set_title(title, fontsize=12)
    out_name = os.path.basename(result["image_path"]).replace(".", "_pred.")
    out_path = os.path.join(config.VIS_DIR, out_name)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"可视化结果已保存: {out_path}")


def predict_batch_demo(image_paths: list) -> None:
    """批量预测示例（教学用）。"""
    for path in image_paths:
        if os.path.isfile(path):
            predict_single_image(path, save_vis=True)
        else:
            print(f"跳过不存在的文件: {path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="单张图片眼镜检测推理")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="待预测图片的相对路径，例如 ./data/test/face01.jpg",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=config.BEST_MODEL_PATH,
        help="模型权重相对路径",
    )
    parser.add_argument(
        "--vis",
        action="store_true",
        help="是否保存可视化图片",
    )
    args = parser.parse_args()

    predict_single_image(args.image, args.checkpoint, save_vis=args.vis)
