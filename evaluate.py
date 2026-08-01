# ============================================================
# 模型评估：在测试集上评估、可视化结果
# ============================================================

import os
import sys
import numpy as np
import torch
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)
import warnings
warnings.filterwarnings("ignore")

import config
from model import AudioResNet

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 设置中文字体
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False


def load_model(model_path):
    """加载训练好的模型"""
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

    model_cfg = checkpoint['config']
    model = AudioResNet(
        num_classes=model_cfg.get('num_classes', 2),
        dropout_rate=0.25
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"[模型加载] {model_path}")
    print(f"  训练 epoch: {checkpoint['epoch']}")
    print(f"  验证 F1: {checkpoint['val_f1']:.4f}")
    print(f"  验证 Acc: {checkpoint['val_acc']:.4f}")

    return model, checkpoint


def evaluate_on_test(model, device):
    """在测试集上评估"""
    test_dir = config.FEATURES_DIR / "test"

    if not test_dir.exists():
        print(f"[警告] 测试集目录不存在: {test_dir}")
        return None

    test_feat = np.load(test_dir / "features.npy")
    test_labels = np.load(test_dir / "labels.npy")

    print(f"\n[测试集评估]")
    print(f"  样本数: {len(test_labels)}")
    print(f"  标签分布: bigdog={np.sum(test_labels==0)}, hajimi={np.sum(test_labels==1)}")

    # 推理
    model.to(device)
    model.eval()

    all_probs = []
    all_preds = []

    with torch.no_grad():
        for i in range(0, len(test_feat), config.BATCH_SIZE):
            batch = torch.FloatTensor(test_feat[i:i+config.BATCH_SIZE]).to(device)
            outputs = model(batch)
            probs = torch.softmax(outputs, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_preds.append(outputs.argmax(1).cpu().numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_preds = np.concatenate(all_preds, axis=0)

    # 计算指标
    accuracy = np.mean(all_preds == test_labels)
    report = classification_report(
        test_labels, all_preds,
        target_names=['bigdogbark', 'hajimi'],
        output_dict=True
    )
    cm = confusion_matrix(test_labels, all_preds)

    # 打印结果
    print(f"\n  {'='*50}")
    print(f"  测试结果")
    print(f"  {'='*50}")
    print(f"  准确率 (Accuracy): {accuracy:.4f}")
    print(f"\n  分类报告:")
    print(f"  " + classification_report(
        test_labels, all_preds,
        target_names=['bigdogbark', 'hajimi']
    ).replace('\n', '\n  '))

    print(f"  混淆矩阵:")
    print(f"             预测_bigdog  预测_hajimi")
    print(f"  真实_bigdog     {cm[0,0]:5d}        {cm[0,1]:5d}")
    print(f"  真实_hajimi     {cm[1,0]:5d}        {cm[1,1]:5d}")

    # 保存结果
    results = {
        'accuracy': float(accuracy),
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
        'test_samples': len(test_labels),
        'class_distribution': {
            'bigdogbark': int(np.sum(test_labels == 0)),
            'hajimi': int(np.sum(test_labels == 1))
        }
    }

    with open(config.RESULTS_DIR / "test_results.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    return all_probs, all_preds, test_labels, results


def plot_training_history():
    """绘制训练曲线"""
    history_path = config.RESULTS_DIR / "training_history.json"

    if not history_path.exists():
        print(f"[跳过] 找不到训练历史: {history_path}")
        return

    with open(history_path, 'r', encoding='utf-8') as f:
        history = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='训练 Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='验证 Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('训练 & 验证 Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history['train_acc'], 'b-', label='训练 Acc', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 'r-', label='验证 Acc', linewidth=2)
    axes[1].axvline(x=history['best_epoch'], color='g', linestyle='--',
                    label=f"最佳 Epoch ({history['best_epoch']})")
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('训练 & 验证 Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # F1 Score
    axes[2].plot(epochs, history['val_f1'], 'g-', label='验证 F1', linewidth=2)
    axes[2].axvline(x=history['best_epoch'], color='g', linestyle='--',
                    label=f"最佳 Epoch ({history['best_epoch']})")
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('F1 Score')
    axes[2].set_title('验证 F1 Score')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = config.RESULTS_DIR / "training_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[图表] 训练曲线已保存: {save_path}")


def plot_roc_curve(probs, labels):
    """绘制 ROC 曲线"""
    fpr, tpr, _ = roc_curve(labels, probs[:, 1])
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 7))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], 'r--', linewidth=1, label='随机分类器')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假阳性率 (FPR)')
    plt.ylabel('真阳性率 (TPR)')
    plt.title('ROC 曲线')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)

    save_path = config.RESULTS_DIR / "roc_curve.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[图表] ROC 曲线已保存: {save_path} (AUC={roc_auc:.4f})")


def plot_confusion_matrix(cm):
    """绘制混淆矩阵"""
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('混淆矩阵')
    plt.colorbar()

    classes = ['bigdogbark', 'hajimi']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)

    # 添加数值标签
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontsize=16, fontweight='bold')

    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.tight_layout()

    save_path = config.RESULTS_DIR / "confusion_matrix.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[图表] 混淆矩阵已保存: {save_path}")


def main():
    print("=" * 60)
    print("📊 模型评估")
    print("=" * 60)

    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 加载模型
    model_path = config.MODELS_DIR / "best_model.pth"
    if not model_path.exists():
        print(f"[错误] 模型文件不存在: {model_path}")
        print(f"  请先运行 train.py 训练模型")
        sys.exit(1)

    model, checkpoint = load_model(model_path)

    # 1. 在测试集上评估
    result = evaluate_on_test(model, device)

    if result is not None:
        probs, preds, labels, results = result

        # 2. 绘制图表
        plot_training_history()
        plot_roc_curve(probs, labels)
        plot_confusion_matrix(np.array(results['confusion_matrix']))

    print(f"\n{'='*60}")
    print("✅ 评估完成！")
    print(f"{'='*60}")
    print(f"  所有结果保存在: {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()