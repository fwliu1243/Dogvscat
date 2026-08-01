# ============================================================
# 全流程一键运行脚本
# 用法: python run_pipeline.py [--skip-preprocess] [--skip-train]
# ============================================================

import os
import sys
import argparse
import subprocess
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def run_script(script_name, description):
    """运行单个 Python 脚本"""
    print(f"\n{'#'*60}")
    print(f"# {description}")
    print(f"{'#'*60}")

    script_path = Path(__file__).parent / script_name

    if not script_path.exists():
        print(f"[错误] 脚本不存在: {script_path}")
        return False

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(Path(__file__).parent),
        capture_output=False,
        text=True
    )

    if result.returncode != 0:
        print(f"\n[失败] {script_name} 退出码: {result.returncode}")
        return False

    print(f"\n[成功] {script_name} 完成")
    return True


def check_dependencies():
    """检查必要的依赖"""
    print("=" * 60)
    print("🔍 检查依赖环境")
    print("=" * 60)

    required = {
        'numpy': 'numpy',
        'librosa': 'librosa',
        'soundfile': 'soundfile',
        'sklearn': 'scikit-learn',
        'torch': 'torch',
        'matplotlib': 'matplotlib',
        'tqdm': 'tqdm',
    }

    missing = []
    for module, package in required.items():
        try:
            __import__(module)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} (需要安装)")
            missing.append(package)

    if missing:
        print(f"\n[提示] 请安装缺失的依赖:")
        print(f"  pip install {' '.join(missing)}")
        return False

    print(f"\n[检查] GPU 可用: {__import__('torch').cuda.is_available()}")
    print(f"\n✅ 所有依赖就绪")
    return True


def main():
    parser = argparse.ArgumentParser(
        description='音频二分类全流程 (bigdogbark vs hajimi)'
    )
    parser.add_argument('--skip-deps', action='store_true',
                        help='跳过依赖检查')
    parser.add_argument('--skip-preprocess', action='store_true',
                        help='跳过数据预处理和特征提取')
    parser.add_argument('--skip-train', action='store_true',
                        help='跳过训练')
    parser.add_argument('--skip-evaluate', action='store_true',
                        help='跳过评估')

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("🎵 音频二分类全流程")
    print("   bigdogbark vs hajimi")
    print("=" * 60)

    steps = []

    # Step 1: 依赖检查
    if not args.skip_deps:
        steps.append(('依赖检查', check_dependencies))
        if not check_dependencies():
            print("\n请先安装依赖后再运行")
            return
    else:
        print("\n[跳过] 依赖检查")

    # Step 2: 数据预处理 + 特征提取
    if not args.skip_preprocess:
        if not run_script('preprocess.py', 'Step 1/3: 数据预处理与增强'):
            print("\n[终止] 预处理失败")
            return

        if not run_script('extract_features.py', 'Step 2/3: 特征提取'):
            print("\n[终止] 特征提取失败")
            return
    else:
        print("\n[跳过] 数据预处理和特征提取")

    # Step 3: 训练
    if not args.skip_train:
        if not run_script('train.py', 'Step 3/3: 模型训练'):
            print("\n[终止] 训练失败")
            return
    else:
        print("\n[跳过] 训练")

    # Step 4: 评估
    if not args.skip_evaluate:
        if not run_script('evaluate.py', 'Step 4/4: 模型评估'):
            print("\n[警告] 评估失败，但训练已完成")
    else:
        print("\n[跳过] 评估")

    # 完成
    print("\n" + "=" * 60)
    print("✅ 全流程完成！")
    print("=" * 60)
    print(f"\n项目文件结构:")
    print(f"  data/         - 原始音频文件")
    print(f"  processed/    - 处理后的数据")
    print(f"  features/     - 提取的特征")
    print(f"  models/       - 训练好的模型")
    print(f"  results/      - 评估结果和图表")
    print(f"\n使用方法:")
    print(f"  单文件推理:  python infer.py <音频文件.mp3>")
    print(f"  批量推理:    python infer.py <音频目录/>")
    print(f"  指定模型:    python infer.py <音频文件> --model <模型路径>")


if __name__ == "__main__":
    main()