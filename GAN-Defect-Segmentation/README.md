# 用条件 GAN 生成缺陷掩膜

这是 2023 年的 Pix2Pix 风格分割实验。输入一张表面图像，生成器预测同尺寸的缺陷掩膜，白色区域表示缺陷。判别器同时看到原图和掩膜，学习区分标注与预测。

## 从 ModelScope 运行预览

在本目录使用 Python 3.11 或 3.12 执行以下命令。

```bash
python -m pip install "torch>=2.6" torchvision Pillow "modelscope>=1.40.1"
python archive_preview.py
```

脚本自动从 [SindreYang/SindreVision](https://www.modelscope.cn/datasets/SindreYang/SindreVision/files) 的 `GAN-Defect-Segmentation/` 下载 `images.zip`（300 张配对图）和 `last_model.pt`（约 623 MiB）。复用 ModelScope 缓存，每次读取前检查 SHA-256。CPU 推理输出 `outputs/preview-0.png`，从左到右依次是输入、预测、标注。用 `python -c "from archive_preview import preview; preview(2)"` 切换样本。

**推理限制**　检查点包含八层编码器，归档训练代码使用四层编码器。预览按张量名称和形状重建八层 U-Net 并严格加载参数。激活函数和跳连顺序是推断值，无法确认与原训练版本完全一致。首张样本的预测存在彩色网格伪影，仅用于检查加载和推理流程。

## 阅读顺序

1. [训练入口](main.py) 用 torchvision 的 ImageFolder 读取拼接图。每张图宽 512 像素，左半是标注，右半是输入。历史目录中的点云数据类没有参与这条训练流程。
2. [网络定义](src/models/components/my_net.py) 包含生成器、判别器、像素注意力和残差模块。
3. [训练步骤](src/models/my_module.py) 先更新判别器，再更新生成器。生成器损失为对抗损失加上 0.1 倍的 L1 损失。具体参数见[实验配置](configs/my_envs/default.yaml)。

## 复现实验前请注意

- 原代码在拆分前对整张拼接图做随机水平翻转，会交换输入和标注。复现时应先切分，再对两半同步翻转。
- 训练脚本使用 CUDA。运行 main.py 时若默认 datasets 目录不存在，将自动读取同一份 ModelScope 图片包。本地目录优先，自定义路径仍按 ImageFolder 读取。训练不加载不兼容的八层权重，请勿将其复制到训练目录。训练流程尚未复验。
- 训练循环返回的准确率固定为 0，不能用它判断分割质量。本归档没有经过验证的精度指标。

快照取自本地 Gan_seg 分支，基线为 1e49a93，包含当时未提交的模型和训练改动。保留原有算法行为。训练图片和原始权重由 ModelScope 托管，截图、日志和无关模板未收录。
