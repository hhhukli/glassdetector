"""
项目全局配置：所有路径均为相对路径，便于在不同机器上直接运行。
"""

# ---------- 数据路径 ----------
TRAIN_CSV = "./data/labels/train.csv"
VAL_CSV = "./data/labels/val.csv"
TRAIN_IMAGE_ROOT = "./data/train"
VAL_IMAGE_ROOT = "./data/val"

# ---------- 模型与输出 ----------
MODEL_SAVE_DIR = "./models"
BEST_MODEL_PATH = "./models/best_model.pth"
LOG_DIR = "./outputs/logs"
VIS_DIR = "./outputs/visualizations"

# ---------- 模型选择（迁移学习） ----------
# 可选值:
#   "custom"             -> 使用项目自带的简易 CNN（需较多数据）
#   "resnet18"           -> 轻量，速度快，推荐！
#   "resnet34"           -> 稍大，精度略高
#   "resnet50"           -> 更大，需要 GPU
#   "mobilenet_v3_small" -> 超轻量，适合 CPU/移动端
#   "mobilenet_v3_large" -> 轻量，精度不错
PRETRAINED_MODEL_NAME = "resnet18"

# 是否冻结主干网络（只训练分类头）
# True  -> 只训练新增的分类层，数据量少时推荐（每类30~50张即可）
# False -> 全部参数微调，数据量较多时效果更好（每类200+张）
FREEZE_BACKBONE = True

# ---------- 图像与数据加载 ----------
# 预训练模型一般用 224x224；自定义模型可用 128x128
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0           # Windows 下建议设为 0，避免多进程问题

# ---------- 训练超参数 ----------
LEARNING_RATE = 0.001
# 使用预训练 + 冻结主干时，分类头学习率可以稍大
CLASSIFIER_LR = 0.01       # 分类头专用的学习率（当 FREEZE_BACKBONE=False 时备用）
EPOCHS = 10
NUM_CLASSES = 2           # 二分类：0=不戴眼镜, 1=戴眼镜

# ---------- 推理 ----------
CLASS_NAMES = {0: "不戴眼镜", 1: "戴眼镜"}

# ImageNet 风格归一化（三通道均值与标准差，便于稳定训练）
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]
