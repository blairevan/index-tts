#!/bin/bash
set -e

# ==============================================================================
# WhisperX 独立环境与模型离线下载脚本
#
# 说明：由于 WhisperX 的部分依赖（如 numpy>=2.1.0）与当前 IndexTTS 主环境
# (numpy==1.26.2) 存在冲突，此脚本会创建一个完全隔离的虚拟环境来进行下载和运行。
# ==============================================================================

# 配置目标模型（按需修改）
TARGET_MODEL="large-v2"
TARGET_LANGS="zh,en"

# 配置缓存目录（所有的模型文件将被下载到此目录）
CACHE_DIR="$(pwd)/whisperx_offline_models"
export HF_HOME="$CACHE_DIR/huggingface"
export TORCH_HOME="$CACHE_DIR/torch"
export XDG_CACHE_HOME="$CACHE_DIR/xdg"

echo "========== 1. 准备隔离的虚拟环境 =========="
VENV_DIR="$(pwd)/whisperx_venv"

if command -v uv &> /dev/null; then
    echo "检测到 uv 工具，使用 uv 创建虚拟环境和安装依赖..."
    uv venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    # 根据服务器是否存在 GPU，可按需添加 `--index-url https://download.pytorch.org/whl/cu121`
    uv pip install torch torchaudio
    uv pip install git+https://github.com/m-bain/whisperX.git
else
    echo "未检测到 uv，使用标准 Python venv..."
    python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    # 默认下载 CPU 版本 PyTorch 以节省流量（如果服务器有 GPU 且需要测试，可自行去掉 --index-url）
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    pip install git+https://github.com/m-bain/whisperX.git
fi

echo "========== 2. 下载 WhisperX 模型 =========="
mkdir -p "$CACHE_DIR"

# 生成临时 Python 下载脚本
cat << 'PYEOF' > "$CACHE_DIR/download.py"
import os
import argparse
import whisperx
import torch

def main():
    parser = argparse.ArgumentParser(description="Download WhisperX models for offline use.")
    parser.add_argument("--model", type=str, default="large-v2", help="Whisper model size")
    parser.add_argument("--languages", type=str, default="zh,en", help="Comma-separated language codes")
    args = parser.parse_args()

    # 默认使用 CPU 进行模型下载阶段的加载验证，如果你的服务器有 GPU，则使用 cuda
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"验证设备: {device}, 精度: {compute_type}")
    
    # 1. 下载 Whisper 基础模型 (faster-whisper)
    print(f"\n[1/3] 下载 Whisper 基础模型: {args.model}...")
    whisperx.load_model(args.model, device=device, compute_type=compute_type)
    print(">>> 基础模型下载完成！")

    # 2. 下载多语言强制对齐模型 (Forced Alignment Models)
    print("\n[2/3] 下载多语言对齐模型...")
    languages = [lang.strip() for lang in args.languages.split(",")]
    for lang in languages:
        print(f"  -> 正在下载 [{lang}] 语言对齐模型...")
        try:
            whisperx.load_align_model(language_code=lang, device=device)
            print(f"  -> [{lang}] 下载成功！")
        except Exception as e:
            print(f"  -> [{lang}] 下载失败: {e}")
            
    # 3. 下载 VAD 模型 (Silero VAD)
    print("\n[3/3] 下载 VAD 模型...")
    whisperx.vad.load_vad_model(device, vad_onset=0.500, vad_offset=0.363, use_auth_token=None)
    print(">>> VAD 模型下载完成！")
    
if __name__ == "__main__":
    main()
PYEOF

echo "执行 Python 下载逻辑..."
python3 "$CACHE_DIR/download.py" --model "$TARGET_MODEL" --languages "$TARGET_LANGS"

echo "========== 下载全部完成 =========="
echo "所有离线模型已集中保存至: $CACHE_DIR"
echo ""
echo "【离线环境迁移及使用说明】"
echo "1. 将 $CACHE_DIR 整个文件夹打包（如 tar -czvf models.tar.gz whisperx_offline_models），并传输到离线服务器。"
echo "2. 在离线服务器上，运行 WhisperX 之前，请务必设置以下环境变量（替换为实际解压后的绝对路径）："
echo "   export HF_HOME=/你的离线路径/whisperx_offline_models/huggingface"
echo "   export TORCH_HOME=/你的离线路径/whisperx_offline_models/torch"
echo "   export XDG_CACHE_HOME=/你的离线路径/whisperx_offline_models/xdg"
echo "   export HF_HUB_OFFLINE=1  # 强制 Hugging Face Hub 使用本地缓存，避免请求网络报错"
