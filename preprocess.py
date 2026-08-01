# ============================================================
# 数据预处理：滑动窗口切片 + 数据增强 + 划分
# ============================================================

import os
import sys
import numpy as np
import librosa
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

import config

# 设置输出编码
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def reorganize_data():
    """将原始 mp3 文件整理到 data/ 目录下"""
    print("\n" + "=" * 60)
    print("[1/4] 整理原始数据到 data/ 目录")
    print("=" * 60)

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    src_bigdog = config.ROOT_DIR / "bigdogbark"
    dst_bigdog = config.BIGDOG_DIR
    if src_bigdog.exists() and not dst_bigdog.exists():
        import shutil
        shutil.move(str(src_bigdog), str(dst_bigdog))
    elif dst_bigdog.exists():
        print(f"  bigdogbark 已存在于 data/ 目录")

    src_hajimi = config.ROOT_DIR / "hajimi"
    dst_hajimi = config.HAJIMI_DIR
    if src_hajimi.exists() and not dst_hajimi.exists():
        import shutil
        shutil.move(str(src_hajimi), str(dst_hajimi))
    elif dst_hajimi.exists():
        print(f"  hajimi 已存在于 data/ 目录")

    bigdog_files = sorted(config.BIGDOG_DIR.glob("*.mp3"))
    hajimi_files = sorted(config.HAJIMI_DIR.glob("*.mp3"))

    # 打印时长信息
    print(f"\n  bigdogbark: {len(bigdog_files)} 个文件")
    total_dur = 0
    for f in bigdog_files:
        dur = librosa.get_duration(path=str(f))
        total_dur += dur
        print(f"    {f.name}: {dur:.1f}s")
    print(f"    总时长: {total_dur:.0f}s ({total_dur/60:.1f}min)")

    print(f"\n  hajimi: {len(hajimi_files)} 个文件")
    total_dur = 0
    for f in hajimi_files:
        dur = librosa.get_duration(path=str(f))
        total_dur += dur
        print(f"    {f.name}: {dur:.1f}s")
    print(f"    总时长: {total_dur:.0f}s ({total_dur/60:.1f}min)")

    return bigdog_files, hajimi_files


def slice_audio(audio, sr, window_duration=3.0, stride=1.5):
    """
    滑动窗口切片
    audio: 1-D numpy array
    sr: 采样率
    window_duration: 窗口长度（秒）
    stride: 步长（秒）
    返回: list of segments
    """
    window_len = int(sr * window_duration)
    step = int(sr * stride)

    if len(audio) < window_len:
        # 太短：补零处理
        padded = np.pad(audio, (0, window_len - len(audio)), mode='constant')
        return [padded]

    segments = []
    for start in range(0, len(audio) - window_len + 1, step):
        segment = audio[start:start + window_len].copy()
        # 归一化
        max_val = np.max(np.abs(segment))
        if max_val > 0:
            segment = segment / max_val
        segments.append(segment)

    return segments


def time_stretch_simple(audio, rate):
    """简单的时间拉伸（numpy 插值实现）"""
    if rate == 1.0:
        return audio.copy()
    old_len = len(audio)
    new_len = int(old_len / rate)
    indices = np.linspace(0, old_len - 1, new_len)
    stretched = np.interp(indices, np.arange(old_len), audio).astype(np.float32)
    return stretched


def pitch_shift_simple(audio, sr, n_steps):
    """简单的音高变换"""
    if n_steps == 0:
        return audio.copy()
    rate = 2.0 ** (-n_steps / 12.0)
    stretched = time_stretch_simple(audio, rate)
    target_len = len(audio)
    if len(stretched) != target_len:
        indices = np.linspace(0, len(stretched) - 1, target_len)
        shifted = np.interp(indices, np.arange(len(stretched)), stretched).astype(np.float32)
    else:
        shifted = stretched
    return shifted


def augment_segment(audio, sr, augment_count=2):
    """
    对单个切片做数据增强
    返回: list of augmented segments (包括原始)
    """
    result = [audio.copy().astype(np.float32)]

    for _ in range(augment_count):
        choice = np.random.randint(0, 3)
        if choice == 0:
            # 时间拉伸
            rate = np.random.uniform(0.8, 1.25)
            try:
                aug = time_stretch_simple(audio.copy(), rate)
                target_len = len(audio)
                if len(aug) > target_len:
                    start = (len(aug) - target_len) // 2
                    aug = aug[start:start + target_len]
                elif len(aug) < target_len:
                    aug = np.pad(aug, (0, target_len - len(aug)), mode='constant')
                result.append(aug.astype(np.float32))
            except Exception:
                pass
        elif choice == 1:
            # 音高变换
            steps = np.random.randint(-3, 4)
            try:
                aug = pitch_shift_simple(audio.copy(), sr, steps)
                result.append(aug.astype(np.float32))
            except Exception:
                pass
        else:
            # 加噪
            noise_level = np.random.uniform(0.002, 0.01)
            try:
                noise = np.random.randn(len(audio)).astype(np.float32) * noise_level
                aug = np.clip(audio + noise, -1.0, 1.0).astype(np.float32)
                result.append(aug)
            except Exception:
                pass

    return result


def process_all():
    """滑动窗口切片 + 数据增强"""
    print("\n" + "=" * 60)
    print("[2/4] 滑动窗口切片 + 数据增强")
    print("=" * 60)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    bigdog_files = sorted(config.BIGDOG_DIR.glob("*.mp3"))
    hajimi_files = sorted(config.HAJIMI_DIR.glob("*.mp3"))

    all_audio = []
    all_labels = []
    file_names = []

    # ============================================================
    # 处理 bigdogbark (label=0) - 密集切片
    # ============================================================
    bigdog_stride = 0.75  # 秒
    bigdog_augment = 1    # 每段额外增强数

    print(f"\n  [bigdogbark] stride={bigdog_stride}s, augment={bigdog_augment}×")
    for fp in tqdm(bigdog_files, desc="  bigdogbark"):
        try:
            audio, sr = librosa.load(str(fp), sr=config.SAMPLE_RATE, mono=True)
            segments = slice_audio(audio, sr,
                                   window_duration=config.DURATION,
                                   stride=bigdog_stride)

            for seg_idx, seg in enumerate(segments):
                augmented = augment_segment(seg, sr, augment_count=bigdog_augment)
                for aug_idx, aug_seg in enumerate(augmented):
                    suffix = f"_s{seg_idx}_a{aug_idx}" if aug_idx > 0 else f"_s{seg_idx}"
                    name = f"bigdog_{fp.stem}{suffix}"
                    all_audio.append(aug_seg)
                    all_labels.append(0)
                    file_names.append(name)
        except Exception as e:
            print(f"\n  [错误] {fp.name}: {e}")

    # ============================================================
    # 处理 hajimi (label=1) - 稀疏切片（数据量已充足）
    # ============================================================
    hajimi_stride = 2.5  # 秒
    hajimi_augment = 1

    print(f"\n  [hajimi] stride={hajimi_stride}s, augment={hajimi_augment}×")
    for fp in tqdm(hajimi_files, desc="  hajimi"):
        try:
            audio, sr = librosa.load(str(fp), sr=config.SAMPLE_RATE, mono=True)
            segments = slice_audio(audio, sr,
                                   window_duration=config.DURATION,
                                   stride=hajimi_stride)

            for seg_idx, seg in enumerate(segments):
                augmented = augment_segment(seg, sr, augment_count=hajimi_augment)
                for aug_idx, aug_seg in enumerate(augmented):
                    suffix = f"_s{seg_idx}_a{aug_idx}" if aug_idx > 0 else f"_s{seg_idx}"
                    name = f"hajimi_{fp.stem}{suffix}"
                    all_audio.append(aug_seg)
                    all_labels.append(1)
                    file_names.append(name)
        except Exception as e:
            print(f"\n  [错误] {fp.name}: {e}")

    # 转换为 numpy 数组
    all_audio = np.array(all_audio, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int32)
    file_names = np.array(file_names)

    n0 = int(np.sum(all_labels == 0))
    n1 = int(np.sum(all_labels == 1))

    print(f"\n  处理完成: 共 {len(all_audio)} 个样本")
    print(f"    - bigdogbark (label=0): {n0} 个")
    print(f"    - hajimi (label=1): {n1} 个")

    # 如果 hajimi 过多，随机下采样以平衡
    if n1 > n0 * 1.5:
        ratio = n0 * 1.2 / n1  # 保持 hajimi 稍多
        keep_indices = np.where(all_labels == 0)[0]
        hajimi_indices = np.where(all_labels == 1)[0]
        np.random.seed(config.RANDOM_SEED)
        keep_hajimi = np.random.choice(hajimi_indices,
                                        size=int(len(hajimi_indices) * ratio),
                                        replace=False)
        keep_indices = np.sort(np.concatenate([keep_indices, keep_hajimi]))
        all_audio = all_audio[keep_indices]
        all_labels = all_labels[keep_indices]
        file_names = file_names[keep_indices]
        print(f"  [平衡] 下采样后: {len(all_audio)} 个样本")
        print(f"    - bigdogbark: {int(np.sum(all_labels==0))} 个")
        print(f"    - hajimi: {int(np.sum(all_labels==1))} 个")

    return all_audio, all_labels, file_names


def split_and_save(audio, labels, file_names):
    """划分训练集/验证集/测试集并保存"""
    print("\n" + "=" * 60)
    print("[3/4] 划分数据集并保存")
    print("=" * 60)

    n_total = len(labels)
    if n_total < 4:
        print("[错误] 样本太少，无法划分")
        sys.exit(1)

    # 调整划分比例（如果样本量小）
    if n_total < 40:
        test_size = max(0.15, 4 / n_total)
        val_size = max(0.15, 3 / n_total)
    else:
        test_size = config.TEST_SIZE
        val_size = config.VAL_SIZE

    train_val_idx, test_idx = train_test_split(
        np.arange(n_total),
        test_size=test_size,
        stratify=labels,
        random_state=config.RANDOM_SEED
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_size / (1 - test_size),
        stratify=labels[train_val_idx],
        random_state=config.RANDOM_SEED
    )

    # 如果验证集太小，从训练集中再分一些
    if len(val_idx) < 4:
        print(f"  [调整] 验证集太小 ({len(val_idx)}), 从训练集补充")
        train_idx, val_idx = train_test_split(
            np.concatenate([train_idx, val_idx]),
            test_size=max(0.15, 6 / len(train_val_idx)),
            stratify=labels[np.concatenate([train_idx, val_idx])],
            random_state=config.RANDOM_SEED
        )

    splits = {'train': train_idx, 'val': val_idx, 'test': test_idx}

    for split_name, idx in splits.items():
        split_dir = config.PROCESSED_DIR / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        # 清空旧数据
        for old_file in split_dir.glob("*.npy"):
            old_file.unlink()

        np.save(split_dir / "audio.npy", audio[idx])
        np.save(split_dir / "labels.npy", labels[idx])
        np.save(split_dir / "file_names.npy", file_names[idx])

        n0 = int(np.sum(labels[idx] == 0))
        n1 = int(np.sum(labels[idx] == 1))
        print(f"  {split_name}: {len(idx)} 个样本 (bigdog={n0}, hajimi={n1})")

    print(f"\n  数据已保存到: {config.PROCESSED_DIR}")


def main():
    print("=" * 60)
    print("🎵 音频二分类 - 滑动窗口切片 + 数据增强")
    print("=" * 60)

    bigdog_files, hajimi_files = reorganize_data()

    if len(bigdog_files) == 0 or len(hajimi_files) == 0:
        print("\n[错误] 缺少某一类别的音频文件，请检查 data/ 目录")
        sys.exit(1)

    audio, labels, file_names = process_all()
    split_and_save(audio, labels, file_names)

    print("\n" + "=" * 60)
    print("✅ 数据预处理完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()