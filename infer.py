# ============================================================
# 单文件推理：给定一个音频文件，预测 bigdogbark 或 hajimi
# ============================================================

import os
import sys
import numpy as np
import torch
import librosa
from pathlib import Path
import argparse
import warnings
warnings.filterwarnings("ignore")

import config
from model import AudioResNet

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLASS_NAMES = ['bigdogbark', 'hajimi']


def load_inference_model(model_path=None):
    """加载推理模型"""
    if model_path is None:
        model_path = config.MODELS_DIR / "best_model.pth"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}\n请先运行 train.py 训练模型")

    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    model_cfg = checkpoint['config']

    model = AudioResNet(
        num_classes=model_cfg.get('num_classes', 2),
        dropout_rate=0.25
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    # 加载标准化参数
    norm_mean = np.load(config.FEATURES_DIR / "norm_mean.npy")
    norm_std = np.load(config.FEATURES_DIR / "norm_std.npy")
    target_frames = int(np.load(config.FEATURES_DIR / "target_frames.npy")[0])

    return model, device, norm_mean, norm_std, target_frames


def preprocess_audio(file_path, target_sr=config.SAMPLE_RATE,
                     target_duration=config.DURATION):
    """预处理单个音频文件"""
    # 加载音频
    audio, sr = librosa.load(file_path, sr=target_sr, mono=True)

    # 统一长度
    target_len = int(target_sr * target_duration)
    if len(audio) > target_len:
        start = (len(audio) - target_len) // 2
        audio = audio[start:start + target_len]
    elif len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)), mode='constant')

    return audio, sr


def extract_features(audio, sr, norm_mean, norm_std, target_frames):
    """提取特征并标准化"""
    # MFCC
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr,
        n_mfcc=config.N_MFCC,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
        n_mels=config.N_MELS
    )

    # Delta
    delta1 = librosa.feature.delta(mfcc, order=1)
    delta2 = librosa.feature.delta(mfcc, order=2)

    # Mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr,
        n_mels=config.N_MELS,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # 堆叠
    features = np.vstack([mfcc, delta1, delta2, mel_spec_db])

    # 填充或截断
    _, n_frames = features.shape
    if n_frames < target_frames:
        features = np.pad(features, ((0, 0), (0, target_frames - n_frames)),
                          mode='constant')
    elif n_frames > target_frames:
        features = features[:, :target_frames]

    # 标准化
    features = (features - norm_mean) / norm_std

    return features


def predict_file(file_path, model, device, norm_mean, norm_std, target_frames):
    """预测单个文件"""
    # 预处理
    audio, sr = preprocess_audio(file_path)

    # 提取特征
    features = extract_features(audio, sr, norm_mean, norm_std, target_frames)
    features = torch.FloatTensor(features).unsqueeze(0).to(device)  # (1, C, T)

    # 推理
    with torch.no_grad():
        outputs = model(features)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    pred_class = int(np.argmax(probs))
    confidence = probs[pred_class]

    return {
        'class': CLASS_NAMES[pred_class],
        'class_id': pred_class,
        'confidence': float(confidence),
        'probabilities': {
            'bigdogbark': float(probs[0]),
            'hajimi': float(probs[1])
        }
    }


def predict_directory(dir_path, model, device, norm_mean, norm_std, target_frames):
    """批量预测目录中的音频文件"""
    audio_exts = ['.mp3', '.wav', '.flac', '.ogg', '.m4a']
    audio_files = []

    for ext in audio_exts:
        audio_files.extend(Path(dir_path).glob(f"*{ext}"))
        audio_files.extend(Path(dir_path).glob(f"*{ext.upper()}"))

    audio_files = sorted(set(audio_files))

    if not audio_files:
        print(f"[错误] {dir_path} 中没有找到音频文件")
        return []

    print(f"\n找到 {len(audio_files)} 个音频文件\n")
    print(f"{'文件名':<35} {'预测类别':<15} {'置信度':<10} {'bigdogbark':<12} {'hajimi':<12}")
    print("-" * 90)

    results = []
    for fp in audio_files:
        result = predict_file(str(fp), model, device, norm_mean, norm_std,
                              target_frames)
        results.append((fp.name, result))

        print(f"{fp.name:<35} "
              f"{result['class']:<15} "
              f"{result['confidence']:.4f}     "
              f"{result['probabilities']['bigdogbark']:.4f}      "
              f"{result['probabilities']['hajimi']:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description='音频二分类推理: bigdogbark vs hajimi'
    )
    parser.add_argument('input', type=str,
                        help='输入音频文件路径或目录路径')
    parser.add_argument('--model', type=str, default=None,
                        help='模型文件路径 (默认: models/best_model.pth)')
    parser.add_argument('--output', type=str, default=None,
                        help='输出结果 JSON 文件路径 (可选)')

    args = parser.parse_args()

    print("=" * 60)
    print("🔮 音频二分类推理 (bigdogbark vs hajimi)")
    print("=" * 60)

    # 加载模型
    try:
        model, device, norm_mean, norm_std, target_frames = \
            load_inference_model(args.model)
        print(f"[模型] 加载成功 (设备: {device})")
    except FileNotFoundError as e:
        print(f"\n[错误] {e}")
        sys.exit(1)

    # 推理
    input_path = Path(args.input)

    if not input_path.exists():
        print(f"[错误] 路径不存在: {args.input}")
        sys.exit(1)

    if input_path.is_dir():
        results = predict_directory(input_path, model, device,
                                    norm_mean, norm_std, target_frames)
    else:
        result = predict_file(str(input_path), model, device,
                              norm_mean, norm_std, target_frames)
        results = [(input_path.name, result)]

        print(f"\n{'='*60}")
        print(f"📁 文件: {input_path.name}")
        print(f"🎯 预测: {result['class']}")
        print(f"📊 置信度: {result['confidence']:.4f}")
        print(f"📈 概率分布:")
        print(f"   bigdogbark: {result['probabilities']['bigdogbark']:.4f}")
        print(f"   hajimi:     {result['probabilities']['hajimi']:.4f}")
        print(f"{'='*60}")

    # 保存结果
    if args.output and results:
        import json
        output_data = {
            'input': str(args.input),
            'results': [
                {
                    'file': name,
                    'prediction': r['class'],
                    'confidence': r['confidence'],
                    'probabilities': r['probabilities']
                }
                for name, r in results
            ]
        }
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"\n[保存] 结果已写入: {args.output}")


if __name__ == "__main__":
    main()