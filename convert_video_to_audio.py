import os
import sys
from pathlib import Path
from moviepy import VideoFileClip

# 设置 stdout 编码为 utf-8，避免 Windows cmd 的 GBK 编码问题
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ========== 配置 ==========
INPUT_EXT = ".mp4"           # 输入视频扩展名
OUTPUT_EXT = ".mp3"          # 输出音频扩展名
CUT_END_SECONDS = 4          # 去掉结尾多少秒
OUTPUT_DIR = "hajimi" \
# 输出文件夹
# =========================

def main():
    script_dir = Path(__file__).parent
    video_files = sorted(script_dir.glob(f"*{INPUT_EXT}"))

    if not video_files:
        print(f"[错误] 当前目录没有找到 {INPUT_EXT} 文件")
        sys.exit(1)

    # 创建输出目录
    output_dir = script_dir / OUTPUT_DIR
    output_dir.mkdir(exist_ok=True)

    print(f"找到 {len(video_files)} 个视频文件")
    print(f"输出目录: {output_dir}")
    print(f"去掉结尾: {CUT_END_SECONDS}s\n")

    for i, video_path in enumerate(video_files, 1):
        print(f"[{i}/{len(video_files)}] 处理: {video_path.name}")

        try:
            clip = VideoFileClip(str(video_path))
            duration = clip.duration  # 总时长（秒）

            if duration is None:
                print(f"  [WARNING] 无法获取时长，跳过")
                clip.close()
                continue

            if duration <= CUT_END_SECONDS:
                print(f"  [WARNING] 视频时长 ({duration:.1f}s) <= 要裁剪的长度 ({CUT_END_SECONDS}s)，跳过")
                clip.close()
                continue

            # 裁剪：保留从 0 到 (总时长 - 4) 秒
            new_duration = duration - CUT_END_SECONDS
            audio = clip.subclipped(0, new_duration).audio

            # 输出文件名
            out_name = video_path.stem + OUTPUT_EXT
            out_path = output_dir / out_name

            audio.write_audiofile(str(out_path), logger=None)
            audio.close()
            clip.close()

            print(f"  [OK] 已输出: {out_path.name} ({new_duration:.1f}s)")

        except Exception as e:
            print(f"  [FAIL] 失败: {e}")

    print(f"\n完成! 音频文件保存在: {output_dir}")

if __name__ == "__main__":
    main()