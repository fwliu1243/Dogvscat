# Dog vs Cat - 音频二分类 (大狗叫 vs 哈基米)

基于 PyTorch 的音频分类模型，识别音频是狗叫 (bigdogbark) 还是猫叫 (hajimi)。

## 项目结构

```
├── config.py                  # 全局配置
├── preprocess.py              # 数据预处理 (滑动窗口切片 + 数据增强 + 划分)
├── extract_features.py        # 特征提取 (MFCC + Delta + Mel Spectrogram)
├── model.py                   # AudioResNet 模型定义
├── train.py                   # 训练脚本
├── evaluate.py                # 模型评估 (混淆矩阵 / ROC / 分类报告)
├── infer.py                   # 单文件/批量推理
├── convert_video_to_audio.py  # 视频转音频工具
├── demo.py                    # Gradio 交互 Demo
├── run_pipeline.py            # 一键运行全流程
├── data/                      # 原始音频数据 (需自行准备)
├── processed/                 # 预处理后的数据
├── features/                  # 提取的特征
├── models/                    # 训练好的模型
└── results/                   # 评估结果
```

## 模型架构

- **AudioResNet**: 基于残差连接的 CNN 网络
  - MFCC 分支 + Mel Spectrogram 分支 → 自适应特征融合
  - Squeeze-and-Excitation (SE) 通道注意力
  - ChannelNorm 逐通道归一化（适配小 batch）
- **Mixup** 数据增强
- **Label Smoothing** + CrossEntropyLoss
- **Cosine Annealing** 学习率调度
- **Early Stopping** 防止过拟合

## 环境依赖

```bash
pip install torch numpy librosa scikit-learn matplotlib tqdm gradio moviepy
```

## 快速开始

### 1. 准备数据

将音频文件放入 `data/` 目录：
```
data/
├── bigdogbark/   # 狗叫音频
└── hajimi/       # 猫叫音频
```

### 2. 一键运行全流程

```bash
python run_pipeline.py
```

或分步运行：

```bash
# 数据预处理
python preprocess.py

# 特征提取
python extract_features.py

# 训练模型
python train.py

# 模型评估
python evaluate.py
```

### 3. 推理

```bash
# 单文件推理
python infer.py path/to/audio.mp3

# 批量推理
python infer.py path/to/audio_dir/
```

### 4. Gradio Demo

```bash
python demo.py
```

## 已知问题

**模型对狗叫 (bigdogbark) 的召回率/回归效果不理想**。当前阶段模型在识别狗叫类别上表现较弱，可能原因包括：

- 狗叫样本数量和多样性不足
- 狗叫的声学特征变化较大（不同品种、大小、情绪）
- 数据增强策略对狗叫类别的覆盖不够

后续改进方向：扩充狗叫训练数据、调整类别权重、优化特征提取策略。

## License

MIT
