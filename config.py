# ============================================================
# 音频二分类 (bigdogbark vs hajimi) - 全局配置
# ============================================================

import os
from pathlib import Path

# 项目根目录
ROOT_DIR = Path(__file__).parent

# 原始数据路径
DATA_DIR = ROOT_DIR / "data"
BIGDOG_DIR = DATA_DIR / "bigdogbark"
HAJIMI_DIR = DATA_DIR / "hajimi"

# 处理后数据路径
PROCESSED_DIR = ROOT_DIR / "processed"
FEATURES_DIR = ROOT_DIR / "features"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

# 音频参数
SAMPLE_RATE = 22050          # 采样率
DURATION = 3.0               # 统一音频长度（秒）
N_MELS = 128                 # 梅尔滤波器组数量
N_MFCC = 40                  # MFCC 系数数量
N_FFT = 2048                 # FFT 窗口大小
HOP_LENGTH = 512             # 帧移

# 训练参数
TEST_SIZE = 0.25             # 测试集比例
VAL_SIZE = 0.15              # 验证集比例（从训练集中划分）
RANDOM_SEED = 42
BATCH_SIZE = 16  # 原值128过大，8GB显存安全范围16-32
EPOCHS = 60
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 15

# 数据增强参数
AUGMENT_FACTOR = 4           # 每段音频增强倍数（解决样本不平衡）
TIME_STRETCH_RANGE = (0.8, 1.2)
PITCH_SHIFT_STEPS = (-3, 3)
NOISE_FACTOR = 0.005

# 确保目录存在
for d in [PROCESSED_DIR, FEATURES_DIR, MODELS_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print(f"[配置] 项目目录已就绪")
print(f"  - 数据目录: {DATA_DIR}")
print(f"  - 模型目录: {MODELS_DIR}")
print(f"  - 结果目录: {RESULTS_DIR}")