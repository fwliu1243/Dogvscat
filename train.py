# ============================================================
# 训练脚本 (改进版)
# 改进点：
#   1. AudioResNet 残差网络
#   2. Mixup 数据增强
#   3. Cosine Annealing 学习率调度
#   4. Label Smoothing + CrossEntropyLoss (替代 Focal Loss)
#   5. 更小的 batch size 安全训练
# ============================================================

import os
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from pathlib import Path
import time
import json
import warnings
warnings.filterwarnings("ignore")

import config
from model import AudioResNet, mixup_data, mixup_criterion

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class EarlyStopping:
    def __init__(self, patience=20, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
        if self.mode == 'max':
            if score <= self.best_score + self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.counter = 0
        else:
            if score >= self.best_score - self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.counter = 0
        return self.early_stop


def load_features():
    features_dir = config.FEATURES_DIR
    train_feat = np.load(features_dir / "train" / "features.npy")
    train_labels = np.load(features_dir / "train" / "labels.npy")
    val_feat = np.load(features_dir / "val" / "features.npy")
    val_labels = np.load(features_dir / "val" / "labels.npy")
    print(f"\n[数据加载]")
    print(f"  训练集: {train_feat.shape}, 标签分布: {np.bincount(train_labels)}")
    print(f"  验证集: {val_feat.shape}, 标签分布: {np.bincount(val_labels)}")
    return (train_feat, train_labels), (val_feat, val_labels)


def create_dataloaders(train_data, val_data):
    train_feat, train_labels = train_data
    val_feat, val_labels = val_data

    train_dataset = TensorDataset(
        torch.FloatTensor(train_feat), torch.LongTensor(train_labels))
    val_dataset = TensorDataset(
        torch.FloatTensor(val_feat), torch.LongTensor(val_labels))

    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True,
        drop_last=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE * 2, shuffle=False,
        drop_last=False, num_workers=0, pin_memory=True)

    print(f"\n[DataLoader]")
    print(f"  训练批次数: {len(train_loader)}")
    print(f"  验证批次数: {len(val_loader)}")
    return train_loader, val_loader


def train_one_epoch(model, loader, criterion, optimizer, device, mixup_alpha=0.4):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Mixup
        if mixup_alpha > 0:
            mixed_x, y_a, y_b, lam = mixup_data(features, labels, alpha=mixup_alpha)
        else:
            mixed_x, y_a, y_b, lam = features, labels, labels, 1.0

        optimizer.zero_grad()
        outputs = model(mixed_x)

        if mixup_alpha > 0:
            loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
        else:
            loss = criterion(outputs, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * features.size(0)
        pred = outputs.argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(features)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * features.size(0)
        pred = outputs.argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return total_loss / total, correct / total, all_preds, all_labels


def compute_metrics(preds, labels):
    from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
    return {
        'precision': precision_score(labels, preds, average='weighted', zero_division=0),
        'recall': recall_score(labels, preds, average='weighted', zero_division=0),
        'f1_score': f1_score(labels, preds, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(labels, preds).tolist()
    }


def train():
    print("=" * 60)
    print("🚀 开始模型训练 (改进版: ResNet + Mixup)")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  设备: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        torch.cuda.empty_cache()

    set_seed(config.RANDOM_SEED)

    # 加载数据
    (train_feat, train_labels), (val_feat, val_labels) = load_features()
    train_loader, val_loader = create_dataloaders(
        (train_feat, train_labels), (val_feat, val_labels))

    # 创建模型
    model = AudioResNet(num_classes=2, dropout_rate=0.25).to(device)
    print(f"\n[模型信息] 参数: {sum(p.numel() for p in model.parameters()):,}")

    # Label Smoothing CrossEntropy (比 Focal Loss 更适合均衡数据)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # AdamW with weight decay
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-3)

    # Cosine Annealing with warm restarts (比 ReduceLROnPlateau 更好)
    scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    early_stopping = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE, mode='max')

    print(f"\n{'='*60}")
    print(f"开始训练 (epochs={config.EPOCHS}, lr={config.LEARNING_RATE}, Mixup α=0.4)")
    print(f"{'='*60}")

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': [], 'best_epoch': 0}
    best_val_f1 = 0.0
    best_model_path = config.MODELS_DIR / "best_model.pth"
    start_time = time.time()

    for epoch in range(config.EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, mixup_alpha=0.4)

        val_loss, val_acc, val_preds, val_labels_list = validate(model, val_loader, criterion, device)
        metrics = compute_metrics(val_preds, val_labels_list)
        val_f1 = metrics['f1_score']

        scheduler.step()

        history['train_loss'].append(float(train_loss))
        history['train_acc'].append(float(train_acc))
        history['val_loss'].append(float(val_loss))
        history['val_acc'].append(float(val_acc))
        history['val_f1'].append(float(val_f1))

        lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch+1:3d}/{config.EPOCHS} | LR: {lr:.2e} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            history['best_epoch'] = epoch + 1
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_acc': val_acc,
                'config': {'num_classes': 2}
            }, best_model_path)
            print(f"    >>> 保存最佳模型 (Val F1: {val_f1:.4f})")

        if early_stopping(val_f1):
            print(f"\n  ⏰ 早停触发! epoch {epoch+1}")
            break

    elapsed = time.time() - start_time
    history['training_time'] = elapsed
    history['best_val_f1'] = float(best_val_f1)
    history['num_epochs'] = len(history['train_loss'])

    with open(config.RESULTS_DIR / "training_history.json", 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"✅ 训练完成！用时: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"  最佳验证 F1: {best_val_f1:.4f} (epoch {history['best_epoch']})")
    print(f"  模型: {best_model_path}")

    return model, history


if __name__ == "__main__":
    train()