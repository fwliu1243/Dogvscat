# ============================================================
# 特征提取：MFCC, Mel-spectrogram, Delta, Delta-Delta
# ============================================================

import numpy as np
import librosa
from pathlib import Path
import sys
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

import config

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def extract_mfcc_features(audio, sr):
    """提取 MFCC 特征序列"""
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr,
        n_mfcc=config.N_MFCC,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
        n_mels=config.N_MELS
    )
    return mfcc  # shape: (n_mfcc, time_frames)


def extract_melspectrogram(audio, sr):
    """提取梅尔频谱图"""
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr,
        n_mels=config.N_MELS,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH
    )
    # 转为 dB 刻度
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db  # shape: (n_mels, time_frames)


def extract_delta(mfcc):
    """计算一阶和二阶差分"""
    delta1 = librosa.feature.delta(mfcc, order=1)
    delta2 = librosa.feature.delta(mfcc, order=2)
    return delta1, delta2


def extract_all_features(audio, sr):
    """提取所有特征并堆叠"""
    mfcc = extract_mfcc_features(audio, sr)
    delta1, delta2 = extract_delta(mfcc)
    mel = extract_melspectrogram(audio, sr)

    # 堆叠: (n_mfcc + n_mfcc + n_mfcc + n_mels, time_frames)
    features = np.vstack([mfcc, delta1, delta2, mel])

    return features  # shape: (40+40+40+128=248, time_frames)


def standardize_features(features, mean=None, std=None):
    """特征标准化（z-score）"""
    if mean is None:
        mean = np.mean(features, axis=1, keepdims=True)
    if std is None:
        std = np.std(features, axis=1, keepdims=True) + 1e-8

    standardized = (features - mean) / std
    return standardized, mean, std


def pad_or_truncate(features, target_frames=130):
    """将特征填充或截断到固定帧数"""
    _, n_frames = features.shape

    if n_frames < target_frames:
        pad_width = ((0, 0), (0, target_frames - n_frames))
        return np.pad(features, pad_width, mode='constant')
    elif n_frames > target_frames:
        return features[:, :target_frames]
    else:
        return features


def process_dataset():
    """从处理后的数据提取特征"""
    print("\n" + "=" * 60)
    print("[4/4] 提取音频特征")
    print("=" * 60)

    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    # 处理训练集、验证集、测试集
    for split in ['train', 'val', 'test']:
        print(f"\n  处理 {split} 集...")

        split_dir = config.PROCESSED_DIR / split
        audio_path = split_dir / "audio.npy"
        labels_path = split_dir / "labels.npy"

        if not audio_path.exists():
            print(f"    [跳过] 找不到 {audio_path}")
            continue

        audio_data = np.load(audio_path)
        labels_data = np.load(labels_path)

        features_list = []

        for i in tqdm(range(len(audio_data)), desc=f"  {split}"):
            feats = extract_all_features(audio_data[i], config.SAMPLE_RATE)
            features_list.append(feats)

        # 计算目标帧数（训练集的中位数帧数）
        if split == 'train':
            n_frames = [f.shape[1] for f in features_list]
            target_frames = int(np.median(n_frames))
            print(f"    目标帧数: {target_frames}")

            # 拟合标准化参数
            all_train = np.concatenate([f[:, :target_frames] if f.shape[1] > target_frames
                                        else np.pad(f, ((0, 0), (0, target_frames - f.shape[1])),
                                                    mode='constant')
                                        for f in features_list], axis=1)
            global_mean = np.mean(all_train, axis=1, keepdims=True)
            global_std = np.std(all_train, axis=1, keepdims=True) + 1e-8
            np.save(config.FEATURES_DIR / "norm_mean.npy", global_mean)
            np.save(config.FEATURES_DIR / "norm_std.npy", global_std)
            np.save(config.FEATURES_DIR / "target_frames.npy",
                    np.array([target_frames]))
        else:
            norm_stats = {
                'mean': np.load(config.FEATURES_DIR / "norm_mean.npy"),
                'std': np.load(config.FEATURES_DIR / "norm_std.npy")
            }
            target_frames = int(np.load(config.FEATURES_DIR / "target_frames.npy")[0])

        # 标准化 + 填充/截断
        final_features = []
        for feats in features_list:
            # 填充或截断到目标帧数
            feats = pad_or_truncate(feats, target_frames)
            # 标准化（用训练集的 mean/std）
            feats = (feats - global_mean) / global_std
            final_features.append(feats)

        final_features = np.array(final_features, dtype=np.float32)

        # 保存
        out_dir = config.FEATURES_DIR / split
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "features.npy", final_features)
        np.save(out_dir / "labels.npy", labels_data)

        print(f"    特征形状: {final_features.shape}")
        print(f"    已保存到: {out_dir}")

    print(f"\n  特征已保存到: {config.FEATURES_DIR}")


def main():
    print("=" * 60)
    print("🔍 特征提取")
    print("=" * 60)

    process_dataset()

    print("\n" + "=" * 60)
    print("✅ 特征提取完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()