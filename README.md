# 人脸眼镜检测（二分类）— 迁移学习版

基于 **Python + PyTorch** 的人脸眼镜二分类项目：戴眼镜 vs 不戴眼镜。

> 🚀 **支持迁移学习**，使用 ResNet / MobileNet 等预训练模型，**少量数据（每类 30~50 张）即可获得不错效果**！

---

## 环境安装

```bash
pip install -r requirements.txt
```

---

## 数据准备

### 按文件夹存放（推荐）

```
data/
  train/
    no_glasses/    # 不戴眼镜，标签 0
    glasses/       # 戴眼镜，标签 1
  val/
    no_glasses/
    glasses/
```

放好图片后生成 CSV 标签文件：

```bash
python main.py --mode build_csv
```

### 手动编辑 CSV

`data/labels/train.csv` 与 `val.csv` 格式：

| image_path | label |
|------------|-------|
| no_glasses/001.jpg | 0 |
| glasses/002.jpg | 1 |

- `image_path`：相对于 `data/train` 或 `data/val` 的路径  
- `label`：`0` = 不戴眼镜，`1` = 戴眼镜  

---

## 训练

```bash
python main.py --mode train
# 或
python train.py
```

最佳模型保存至：`./models/best_model.pth`

### 预训练模型第一次运行时会自动下载权重

PyTorch 会自动从官方源下载预训练权重（约 40~200 MB），**只需联网一次**，之后会在缓存中直接使用。

---

## 推理

```bash
python predict.py --image ./data/test/your_face.jpg --vis
# 或
python main.py --mode predict --image ./data/test/your_face.jpg --vis
```

---

## 项目结构

```
glassdetector/
├── config.py          # 超参数与路径配置
├── dataset.py         # Pandas + Dataset + DataLoader
├── model.py           # 自定义 CNN + 预训练模型构建
├── train.py           # 训练与验证循环
├── predict.py         # 单图推理与可视化
├── utils.py           # 目录与 CSV 工具
├── main.py            # 统一入口
├── requirements.txt
└── data/              # 数据（需自行准备）
```

---

## 超参数配置（config.py）

打开 `config.py`，你可以调整：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `PRETRAINED_MODEL_NAME` | `"resnet18"` | 预训练模型：`resnet18` / `resnet34` / `resnet50` / `mobilenet_v3_small` / `mobilenet_v3_large` / `custom` |
| `FREEZE_BACKBONE` | `True` | `True`=只训练分类头（数据少时推荐），`False`=全部微调（数据多时效果更好） |
| `IMAGE_SIZE` | `224` | 预训练模型用 224，自定义模型可用 128 |
| `BATCH_SIZE` | `32` | 每批图片数 |
| `LEARNING_RATE` | `0.001` | 学习率 |
| `CLASSIFIER_LR` | `0.01` | 冻结主干时分类头专用学习率 |
| `EPOCHS` | `10` | 训练轮数 |

---

## 可用模型速查表

| 模型 | 参数量 | 速度 | 推荐场景 |
|------|--------|------|---------|
| `resnet18` | 11M | ⚡⚡⚡ | ✅ **最推荐**，速度快效果好 |
| `resnet34` | 21M | ⚡⚡ | 精度略高于 resnet18 |
| `resnet50` | 25M | ⚡ | 需 GPU，精度更高 |
| `mobilenet_v3_small` | 2.5M | ⚡⚡⚡⚡ | 超轻量，CPU 友好 |
| `mobilenet_v3_large` | 5.4M | ⚡⚡⚡ | 轻量且精度不错 |
| `custom` | ~2M | ⚡⚡⚡⚡ | 自定义 CNN，需较多数据 |

---

## 快速上手（三步走）

```bash
# 1️⃣ 安装依赖
pip install -r requirements.txt

# 2️⃣ 放好图片后生成标签
python main.py --mode build_csv

# 3️⃣ 训练 + 预测
python main.py --mode train
python main.py --mode predict --image ./data/test/你的图片.jpg --vis
```

---

## 提示

- 想换模型？只需修改 `config.py` 中的 `PRETRAINED_MODEL_NAME`
- 数据少（每类 < 50 张）→ 设 `FREEZE_BACKBONE = True`
- 数据多（每类 > 200 张）→ 设 `FREEZE_BACKBONE = False` 做全微调
- 训练日志保存在 `./outputs/logs/training_history.csv`
- 可视化结果保存在 `./outputs/visualizations/`

