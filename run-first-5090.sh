#!/bin/bash
# 首跑：Wan 2.1 阿刃挥刀 8 秒小样（G10 验证），5090 实例
# 用法：在实例终端里 nohup bash run-first-5090.sh > /root/autodl-tmp/run-first.log 2>&1 &
set -x
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp
if ! python3 -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))"; then
  echo "torch/cuda not ready, installing torch cu128"
  pip install -U torch --index-url https://download.pytorch.org/whl/cu128
  python3 -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))" || { echo "FATAL: CUDA still unavailable"; exit 1; }
fi
pip install -U "diffusers>=0.32" transformers accelerate imageio imageio-ffmpeg
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Wan-AI/Wan2.1-T2V-1.3B')"
python3 wan21_aren_slash.py --output /root/autodl-tmp/aren-slash-wan21.mp4 --seed 42
echo "DONE rc=$?"
ls -lh /root/autodl-tmp/*.mp4
