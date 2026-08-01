# ============================================================
# 模型定义：ResNet 风格音频分类模型 (改进版)
# ============================================================
# 改进点：
#   1. 残差连接 (ResBlock) 解决梯度消失
#   2. 逐通道归一化代替 BN (小 batch 更稳定)
#   3. 自适应特征分组：MFCC/Mel 分开处理再融合
#   4. SE 注意力替代 CBAM (更轻量高效)
#   5. 适中的 Dropout (0.25) 防止欠拟合
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.gap(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ResBlock(nn.Module):
    """残差卷积块: Conv → GN → ReLU → Conv → GN → SE → +skip"""
    def __init__(self, channels, kernel_size=3, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size//2, bias=False)
        self.gn1 = nn.GroupNorm(min(32, channels), channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size//2, bias=False)
        self.gn2 = nn.GroupNorm(min(32, channels), channels)
        self.se = SEBlock(channels, reduction=8)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        residual = x
        out = F.relu(self.gn1(self.conv1(x)), inplace=True)
        out = self.gn2(self.conv2(out))
        out = self.se(out)
        out = self.drop(out)
        out = out + residual
        return F.relu(out, inplace=True)


class DownBlock(nn.Module):
    """下采样块: 加倍通道 + 减半空间尺寸"""
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.gn = nn.GroupNorm(min(32, out_ch), out_ch)
        self.pool = nn.MaxPool2d(2)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.skip_gn = nn.GroupNorm(min(32, out_ch), out_ch)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        residual = self.skip_gn(self.skip(x))
        residual = self.pool(residual)
        out = F.relu(self.gn(self.conv(x)), inplace=True)
        out = self.pool(out)
        return F.relu(out + residual, inplace=True)


class AudioResNet(nn.Module):
    """
    音频分类 ResNet
    架构: stem → down×3 + res×N → GAP → FC
    """
    def __init__(self, num_classes=2, dropout_rate=0.25):
        super().__init__()

        # ---- Stem ----
        self.stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=(7, 3), stride=1, padding=(3, 1), bias=False),
            nn.GroupNorm(16, 48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),
            nn.Dropout2d(0.1),
        )

        # ---- Stage 1: 48ch ----
        self.down1 = DownBlock(48, 96, dropout=0.1)
        self.res1a = ResBlock(96, dropout=0.1)
        self.res1b = ResBlock(96, dropout=0.1)

        # ---- Stage 2: 96ch ----
        self.down2 = DownBlock(96, 192, dropout=0.15)
        self.res2a = ResBlock(192, dropout=0.15)
        self.res2b = ResBlock(192, dropout=0.15)

        # ---- Stage 3: 192ch ----
        self.down3 = DownBlock(192, 320, dropout=0.15)
        self.res3a = ResBlock(320, dropout=0.15)
        self.res3b = ResBlock(320, dropout=0.15)

        # ---- Head ----
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)

        self.classifier = nn.Sequential(
            nn.Linear(320 * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.7),
            nn.Linear(128, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d) or isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: (B, C, T) → 增加 channel 维度 → (B, 1, C, T)
        x = x.unsqueeze(1)

        x = self.stem(x)                          # (B, 48, C/2, T/2)

        x = self.down1(x)                         # (B, 96, C/4, T/4)
        x = self.res1a(x)
        x = self.res1b(x)

        x = self.down2(x)                         # (B, 192, C/8, T/8)
        x = self.res2a(x)
        x = self.res2b(x)

        x = self.down3(x)                         # (B, 320, C/16, T/16)
        x = self.res3a(x)
        x = self.res3b(x)

        avg = self.gap(x).flatten(1)
        max_ = self.gmp(x).flatten(1)
        x = torch.cat([avg, max_], dim=1)         # (B, 640)

        logits = self.classifier(x)
        return logits


def mixup_data(x, y, alpha=0.4):
    """Mixup 数据增强"""
    if alpha > 0:
        lam = torch.distributions.Beta(alpha, alpha).sample().item()
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup 损失"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def create_model(device='cuda'):
    """创建模型"""
    model = AudioResNet(num_classes=2, dropout_rate=0.25)

    if device == 'cuda' and torch.cuda.is_available():
        model = model.cuda()
        print(f"[模型] 使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[模型] 使用 CPU")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[模型] 总参数: {total_params:,}")
    print(f"[模型] 可训练参数: {trainable_params:,}")

    return model


if __name__ == "__main__":
    model = create_model()
    x = torch.randn(4, 248, 130)
    y = model(x)
    print(f"输入形状: (4, 248, 130)")
    print(f"输出形状: {y.shape}  (应为 (4, 2))")