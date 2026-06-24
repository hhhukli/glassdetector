"""
数据集自动下载 & 整理脚本

从 Kaggle 下载 FaceCropped Glasses vs NoGlasses 数据集，
自动按项目要求的结构整理到 data/ 目录下。

用法:
    python set_up.py
"""

import kagglehub
import os
import random
import shutil

# ============================================================
# 1. 自动下载数据集（KaggleHub 会自动缓存）
# ============================================================
print("=" * 60)
print("正在下载数据集，请稍候...")
print("=" * 60)

dataset_path = kagglehub.dataset_download(
    "sehriyarmemmedli/facecropped-glasses-vs-noglasses-dataset"
)
print(f"✅ 下载完成！原数据保存在: {dataset_path}")

# ============================================================
# 2. 查看实际结构（修 bug 专用）
# ============================================================
print("\n📂 数据集目录结构：")
for root, dirs, files in os.walk(dataset_path):
    level = root.replace(dataset_path, "").count(os.sep)
    indent = " " * 2 * level
    folder_name = os.path.basename(root) or os.path.basename(dataset_path)
    print(f"{indent}{folder_name}/")
    if level < 2:  # 只显示前两层
        for d in dirs:
            print(f"{indent}  {d}/")

# ============================================================
# 3. 实际路径（根据数据集真实结构修正）
# ============================================================
# 数据集里是 train/with_glasses, train/without_glasses
# 而不是根目录下的 glasses, no_glasses
src_train_glasses = os.path.join(dataset_path, "train", "with_glasses")
src_train_no_glasses = os.path.join(dataset_path, "train", "without_glasses")
src_val_glasses = os.path.join(dataset_path, "val", "with_glasses")
src_val_no_glasses = os.path.join(dataset_path, "val", "without_glasses")

# 验证路径存在
for p in [src_train_glasses, src_train_no_glasses, src_val_glasses, src_val_no_glasses]:
    if not os.path.isdir(p):
        print(f"❌ 路径不存在: {p}")
        exit(1)

print("\n✅ 所有源路径验证通过!")

# ============================================================
# 4. 目标路径（项目要求的格式）
# ============================================================
# 我们的项目要求:
#   data/train/glasses/     -> 戴眼镜训练
#   data/train/no_glasses/  -> 不戴眼镜训练
#   data/val/glasses/       -> 戴眼镜验证
#   data/val/no_glasses/    -> 不戴眼镜验证
train_glasses_dir = "./data/train/glasses"
train_no_glasses_dir = "./data/train/no_glasses"
val_glasses_dir = "./data/val/glasses"
val_no_glasses_dir = "./data/val/no_glasses"

for d in [train_glasses_dir, train_no_glasses_dir, val_glasses_dir, val_no_glasses_dir]:
    os.makedirs(d, exist_ok=True)


# ============================================================
# 5. 复制图片函数
# ============================================================
def copy_images(src_dir, dest_dir, max_images=None):
    """复制图片，可选限制数量"""
    all_images = [
        f for f in os.listdir(src_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))
    ]
    print(f"   源目录有 {len(all_images)} 张图片")

    if max_images and len(all_images) > max_images:
        selected_images = random.sample(all_images, max_images)
    else:
        selected_images = all_images

    count = 0
    for img in selected_images:
        shutil.copy2(os.path.join(src_dir, img), os.path.join(dest_dir, img))
        count += 1

    print(f"   ✅ 已复制 {count} 张图片到 {dest_dir}")
    return count


# ============================================================
# 6. 执行复制
# ============================================================
print("\n" + "=" * 60)
print("开始整理数据集...")
print("=" * 60)

# 训练集：各取 500 张（数据集够大就多取点）
print("\n📁 训练集:")
copy_images(src_train_glasses, train_glasses_dir, max_images=500)
copy_images(src_train_no_glasses, train_no_glasses_dir, max_images=500)

# 验证集：直接用数据集自带的 val 全部复制
print("\n📁 验证集:")
copy_images(src_val_glasses, val_glasses_dir)
copy_images(src_val_no_glasses, val_no_glasses_dir)

# ============================================================
# 7. 生成 CSV 标签文件
# ============================================================
print("\n" + "=" * 60)
print("生成 CSV 标签文件...")
print("=" * 60)

# 把项目根目录加入 sys.path
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import build_csv_from_folders

build_csv_from_folders("./data/train", "./data/labels/train.csv")
build_csv_from_folders("./data/val", "./data/labels/val.csv")

# ============================================================
print("\n" + "=" * 60)
print("🎉 全部搞定！现在可以开始训练了！")
print("=" * 60)
print("\n运行训练:")
print("   python main.py --mode train")
print("\n或者调整 config.py 里的参数后再训练:")
print("   - PRETRAINED_MODEL_NAME: 切换模型")
print("   - FREEZE_BACKBONE: 是否冻结主干")
print("   - EPOCHS: 训练轮数")
