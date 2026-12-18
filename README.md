# PyTorch CNN 图像分类练习

基于 PyTorch 的卷积神经网络入门项目，使用 **FashionMNIST** 数据集（10 类服饰灰度图），
手动搭建并训练了 **LeNet** 和 **AlexNet** 两个经典网络，包含训练、验证、测试和结果可视化脚本。

## 项目结构

```text
pytorch/
├── LeNet/
│   ├── LeNext.py           # LeNet 网络结构（2 卷积 + 3 全连接，输入 1×28×28）
│   ├── train.py            # 训练 + 验证（8:2 划分），保存验证集最优权重
│   ├── model_test.py       # 加载权重，在测试集上评估准确率并抽样打印预测结果
│   ├── plot.py             # 可视化一个 batch 的样本图像与标签
│   └── test.py             # 检查 CUDA / GPU 是否可用
├── AlexNet/
│   ├── AlexNet.py          # AlexNet 网络结构（5 卷积 + 3 全连接，输入 1×227×227）
│   ├── train.py            # 训练 + 验证，保存最优权重
│   ├── model_test.py       # 测试集评估
│   ├── plot.py             # 数据可视化
│   └── test.py             # 检查 CUDA / GPU
├── GoogelNet/              # 预留目录（GoogLeNet，待补充）
└── .gitignore              # 忽略数据集、权重、缓存等大文件
```

## 环境要求

| 依赖 | 版本（本机验证） |
| --- | --- |
| Python | 3.12 |
| PyTorch | 2.14.1+cu126 |
| torchvision | 0.29.1+cu126 |
| numpy | 2.5.4 |
| pandas | 3.1.2 |
| matplotlib | 3.11.2 |
| torchsummary | 1.5.1 |

安装（Windows + NVIDIA 显卡，CUDA 12.6 版本）：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install pandas matplotlib torchsummary
```

> 只用 CPU 也可以运行，代码里会自动检测 `torch.cuda.is_available()` 并回退到 CPU。

## 数据集与权重说明

- 使用 `torchvision.datasets.FashionMNIST`，首次运行会自动下载到各模型目录下的 `data/`（约 80 MB）。
- 仓库**不包含**数据集（`data/`）和训练权重（`best_wt_pth/`），已通过 `.gitignore` 排除。
- 测试前需先运行一次 `train.py` 生成 `best_wt_pth/best_wt.pth`；
  `model_test.py` 里的权重路径为绝对路径，换机器后请改成自己的实际路径。
- 若本地还没有数据集，把 `train.py` / `model_test.py` 中 `download=False` 改为 `True`，下载完成后再改回即可。

## 使用方法

在对应模型目录下运行（`LeNet` 或 `AlexNet`）：

```bash
# 1. 检查 GPU 是否可用
python test.py

# 2. 训练并验证（默认 20 个 epoch，Adam，lr=0.001，batch_size=16）
python train.py

# 3. 在测试集上评估
python model_test.py
```

训练过程会：

- 按 8:2 划分训练集 / 验证集；
- 每个 epoch 输出训练与验证的 Loss、Accuracy；
- 验证准确率创新高时保存权重到 `best_wt_pth/best_wt.pth`；
- 结束后把每轮指标写入 `train_process_data.csv`，并绘制 Loss / Accuracy 曲线 `acc_loss.png`。

## 模型要点

- **LeNet**：`Conv(1→6, 5×5, pad 2) → Sigmoid → AvgPool(2) → Conv(6→16, 5×5) → Sigmoid → AvgPool(2) → FC 400→120→84→10`，输入 28×28，参数量约 6.2 万。
- **AlexNet**：`Conv(1→96, 11×11, stride 4) → MaxPool(3, 2) → Conv(96→256, 5×5, pad 2) → MaxPool → Conv(256→384, 3×3) → Conv(384→384) → Conv(384→256) → MaxPool → FC 4096→4096→10`，输入需 Resize 到 227×227，使用 ReLU 与 Dropout(0.5)。

## 备注

- 类别顺序：`T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot`。
- 训练/测试脚本依赖脚本所在目录作为工作目录，请在模型目录内执行，或按需调整相对路径。
