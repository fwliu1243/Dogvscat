# ============================================================
# Gradio Demo UI: 大狗叫 vs 哈基米 音频分类
# ============================================================

import os
os.environ['TORCH_COMPILE_DISABLE'] = '1'

import sys
import numpy as np
import torch
import librosa
import gradio as gr
from pathlib import Path
import json
import warnings
warnings.filterwarnings("ignore")

import config
from model import AudioResNet

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLASS_NAMES = ['大狗叫 (bigdogbark)', '哈基米 (hajimi)']
CLASS_ICONS = ['🐶', '🐱']


_model = None
_norm_params = None


def get_model():
    global _model, _norm_params
    if _model is None:
        model_path = config.MODELS_DIR / "best_model.pth"
        if not model_path.exists():
            raise FileNotFoundError(f"模型不存在: {model_path}\n请先运行 train.py")

        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        model_cfg = checkpoint['config']
        _model = AudioResNet(num_classes=model_cfg.get('num_classes', 2), dropout_rate=0.25)
        _model.load_state_dict(checkpoint['model_state_dict'])
        _model.eval()

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        _model = _model.to(device)

        _norm_params = {
            'mean': np.load(config.FEATURES_DIR / "norm_mean.npy"),
            'std': np.load(config.FEATURES_DIR / "norm_std.npy"),
            'target_frames': int(np.load(config.FEATURES_DIR / "target_frames.npy")[0]),
            'device': device
        }
    return _model, _norm_params


def extract_features(audio, sr):
    _, norm = get_model()
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=config.N_MFCC,
                                 n_fft=config.N_FFT, hop_length=config.HOP_LENGTH, n_mels=config.N_MELS)
    delta1 = librosa.feature.delta(mfcc, order=1)
    delta2 = librosa.feature.delta(mfcc, order=2)
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=config.N_MELS,
                                               n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    features = np.vstack([mfcc, delta1, delta2, mel_spec_db])

    target_frames = norm['target_frames']
    _, n_frames = features.shape
    if n_frames < target_frames:
        features = np.pad(features, ((0, 0), (0, target_frames - n_frames)), mode='constant')
    elif n_frames > target_frames:
        features = features[:, :target_frames]
    features = (features - norm['mean']) / norm['std']
    return features


def predict(audio_file):
    """核心推理函数 - 返回 3 个输出: markdown, dog_label, cat_label"""
    empty_result = "### 请上传或录制音频文件"
    empty_label = "等待中..."

    if audio_file is None:
        return empty_result, empty_label, empty_label

    try:
        model, norm = get_model()
        device = norm['device']

        audio, sr = librosa.load(audio_file, sr=config.SAMPLE_RATE, mono=True, duration=10.0)
        target_len = int(config.SAMPLE_RATE * config.DURATION)

        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)), mode='constant')
        else:
            start = max(0, (len(audio) - target_len) // 2)
            audio = audio[start:start + target_len]

        features = extract_features(audio, sr)
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(features_tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

        dog_conf = float(probs[0])
        cat_conf = float(probs[1])
        pred_class = int(np.argmax(probs))
        confidence = max(dog_conf, cat_conf)

        if confidence > 0.9:
            emoji = "✅"
        elif confidence > 0.7:
            emoji = "⚠️"
        else:
            emoji = "❓"

        result_text = (
            f"## {emoji} {CLASS_ICONS[pred_class]} 预测: **{CLASS_NAMES[pred_class]}**\n\n"
            f"| 类别 | 概率 |\n"
            f"|------|------|\n"
            f"| 🐶 大狗叫 | {dog_conf*100:.1f}% |\n"
            f"| 🐱 哈基米 | {cat_conf*100:.1f}% |\n\n"
            f"**置信度: {confidence*100:.1f}%**"
        )

        dog_text = f"🐶 大狗叫: {dog_conf*100:.1f}%"
        cat_text = f"🐱 哈基米: {cat_conf*100:.1f}%"

        return result_text, dog_text, cat_text

    except Exception as e:
        error_text = f"❌ 推理失败: {str(e)}"
        return error_text, "错误", "错误"


def collect_examples():
    """收集原始 mp3 + 切片后的 npy 音频作为示例"""
    examples = []

    for fp in list(config.BIGDOG_DIR.glob("*.mp3"))[:3]:
        examples.append(str(fp))
    for fp in list(config.HAJIMI_DIR.glob("*.mp3"))[:3]:
        examples.append(str(fp))

    for split_name, label_name in [('train', 'bigdogbark'), ('train', 'hajimi')]:
        split_dir = config.PROCESSED_DIR / split_name
        audio_file = split_dir / "audio.npy"
        labels_file = split_dir / "labels.npy"
        if audio_file.exists() and labels_file.exists():
            audio_data = np.load(audio_file)
            labels_data = np.load(labels_file)
            target_label = 0 if label_name == 'bigdogbark' else 1
            indices = np.where(labels_data == target_label)[0][:2]
            for idx in indices:
                import tempfile
                try:
                    import soundfile as sf
                    seg = audio_data[idx]
                    seg = seg / (np.max(np.abs(seg)) + 1e-8)
                    tmp_path = Path(tempfile.gettempdir()) / f"{label_name}_slice_{idx}.wav"
                    if not tmp_path.exists():
                        sf.write(str(tmp_path), seg, config.SAMPLE_RATE)
                    examples.append(str(tmp_path))
                except ImportError:
                    pass

    return examples


def create_demo():
    custom_css = """
    .result-text { font-size: 18px; text-align: center; padding: 15px; border-radius: 10px; background: #f8f9fa; }
    footer { visibility: hidden; }
    """

    history_path = config.RESULTS_DIR / "training_history.json"
    best_f1, best_epoch = "--", "--"
    if history_path.exists():
        with open(history_path, 'r') as f:
            h = json.load(f)
        best_f1 = f"{h.get('best_val_f1', 0)*100:.1f}%"
        best_epoch = str(h.get('best_epoch', '--'))

    with gr.Blocks(css=custom_css, title="🐶🐱 大狗叫 vs 哈基米 音频分类", theme=gr.themes.Soft()) as demo:
        gr.Markdown(f"""
        # 🐶🐱 大狗叫 vs 哈基米 音频分类

        上传一段大狗叫或哈基米的音频，AI 模型将自动识别。

        > 📊 **模型**: AudioResNet 6.4M | **验证 F1**: {best_f1} | **最佳轮次**: Epoch {best_epoch}
        """)

        with gr.Row():
            with gr.Column(scale=2):
                audio_input = gr.Audio(
                    label="🎵 上传或录制音频",
                    type="filepath",
                    sources=["upload", "microphone"],
                )
                with gr.Row():
                    submit_btn = gr.Button("🚀 开始识别", variant="primary", size="lg")
                    clear_btn = gr.ClearButton(audio_input, value="🗑️ 清除", size="lg")

            with gr.Column(scale=3):
                result_md = gr.Markdown("### 📢 等待输入...", elem_classes="result-text")
                with gr.Row():
                    dog_label = gr.Label(label="🐶 大狗叫", value="--")
                    cat_label = gr.Label(label="🐱 哈基米", value="--")

        examples_list = collect_examples()
        if examples_list:
            gr.Markdown(f"### 📁 快速测试（{len(examples_list)} 个示例）")
            gr.Examples(
                examples=examples_list,
                inputs=audio_input,
                label="点击下方示例自动识别",
            )

        submit_btn.click(
            fn=predict,
            inputs=[audio_input],
            outputs=[result_md, dog_label, cat_label],
        )

        audio_input.change(
            fn=predict,
            inputs=[audio_input],
            outputs=[result_md, dog_label, cat_label],
        )

    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
    )