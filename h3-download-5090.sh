#!/usr/bin/env bash
# h3-ncnn-vulkan 权重＋便携包下载 —— SDM 118 / RTX 5090 实例
# 只下载，不占 GPU。Wan 首跑在跑也不影响（磁盘＋网络 only）。
# 用法（实例 JupyterLab 终端里）：
#   bash h3-download-5090.sh 2>&1 | tee h3-download.log
# 退出码：0＝全部校验通过；2＝磁盘不够；3＝binary 下载失败；4＝权重下载/校验失败。
set -u
START=$(date +%s)
log() { echo "[$(date '+%H:%M:%S')] $*"; }

# ---- 1. 选落点：要 ≥170GB 空闲（131GB 权重＋binary＋流式暂存） ----
# /autodl-pub 为实例数据盘（22:11 实测 5.3T 空闲），放首位；系统盘 / 仅 30G 放不下。
ROOT=""
for cand in /autodl-pub/h3-ncnn /root/autodl-tmp/h3-ncnn /root/h3-ncnn /data/h3-ncnn /mnt/data/h3-ncnn; do
  parent=$(dirname "$cand")
  [ -d "$parent" ] || continue
  free_gb=$(df --output=avail -BG "$parent" 2>/dev/null | tail -1 | tr -dc '0-9')
  log "候选 $parent 空闲 ${free_gb}GB"
  if [ -n "$free_gb" ] && [ "$free_gb" -ge 170 ]; then ROOT="$cand"; break; fi
done
if [ -z "$ROOT" ]; then
  log "FAIL 磁盘不够：没有 ≥170GB 空闲的落点"; df -h; exit 2
fi
mkdir -p "$ROOT/tmp-weights" "$ROOT/models"
export H3_WEIGHT_TMPDIR="$ROOT/tmp-weights"
log "落点 H3_ROOT=$ROOT（请记下，生成脚本要用同一路径）"

# ---- 2. 便携包（Release 20261201 linux） ----
cd "$ROOT" || exit 2
if [ ! -x "$ROOT/h3-ncnn-vulkan" ]; then
  log "下载 binary ..."
  curl -fL --retry 3 --retry-delay 10 --connect-timeout 30 \
    -o h3-ncnn-vulkan-20261201-linux.zip \
    https://github.com/nihui/h3-ncnn-vulkan/releases/download/20261201/h3-ncnn-vulkan-20261201-linux.zip \
    || { log "FAIL binary 下载失败（github release 直连不通，换路再试）"; exit 3; }
  unzip -o h3-ncnn-vulkan-20261201-linux.zip >/dev/null || { log "FAIL 解压失败"; exit 3; }
  chmod +x h3-ncnn-vulkan
fi
./h3-ncnn-vulkan -h 2>&1 | head -5
log "binary 就绪：$(ls -la h3-ncnn-vulkan | awk '{print $5}') 字节"

# ---- 3. 权重（T2VA 基础 128GB ＋ FL2VA 附加 2.9GB；Ref2VA 70GB 本次不下） ----
export HF_ENDPOINT=https://hf-mirror.com
if ! command -v hf >/dev/null 2>&1; then
  python3 -m huggingface_hub --help >/dev/null 2>&1 || pip install -q huggingface_hub
fi
HF_CMD="hf download"
command -v hf >/dev/null 2>&1 || HF_CMD="python3 -m huggingface_hub.cli download"
log "权重源：$HF_ENDPOINT（hf-mirror，实例已验证可达；ModelScope 镜像待 curl 直测，见下方）"
curl -sI --max-time 20 https://modelscope.cn/api/v1/models/nihuisyzl/h3-ncnn | head -3 || true

dl() { # $1=说明 $2..=include 参数
  local desc="$1"; shift
  log "下载 $desc ..."
  for attempt in 1 2; do
    if $HF_CMD nihui-szyl/h3-ncnn --local-dir models "$@" >>h3-download-files.log 2>&1; then
      log "$desc 完成（第 $attempt 次）"; return 0
    fi
    log "$desc 第 $attempt 次失败，重试..."
  done
  log "FAIL $desc 两次失败"; return 1
}
dl "T2VA 基础" \
  --include 'h3/LICENSE' --include 'h3/NOTICE' --include 'h3/processor/*' \
  --include 'h3/text_encoder/*' --include 'h3/vae/decoder.ncnn.*' \
  --include 'h3/audio_vae/decoder.ncnn.*' \
  --include 'h3/transformer/fl2va/transformer-core.ncnn.*' \
  --include 'h3/transformer/fl2va/fixed-build/modulations.ncnn.*' \
  --include 'h3/transformer/fl2va/fixed-modulations-bf16-steps50-none.bin' || exit 4
dl "FL2VA 附加" \
  --include 'h3/vision/*' --include 'h3/vae/encoder_spatial.ncnn.*' \
  --include 'h3/transformer/fl2va/fixed-modulations-bf16-steps50-video.bin' || exit 4

# ---- 4. 校验 ----
log "校验关键文件："
ok=1
for f in \
  models/h3/transformer/fl2va/transformer-core.ncnn.param \
  models/h3/transformer/fl2va/fixed-modulations-bf16-steps50-none.bin \
  models/h3/transformer/fl2va/fixed-modulations-bf16-steps50-video.bin \
  models/h3/vae/decoder.ncnn.param \
  models/h3/audio_vae/decoder.ncnn.param \
  models/h3/vae/encoder_spatial.ncnn.param ; do
  if [ -f "$ROOT/$f" ]; then log "  OK $f"; else log "  MISSING $f"; ok=0; fi
done
[ "$(ls models/h3/vision/ 2>/dev/null | wc -l)" -ge 1 ] && log "  OK vision/ 非空" || { log "  MISSING vision/ 为空"; ok=0; }
du -sh models/h3
[ "$ok" = 1 ] || { log "FAIL 校验未通过"; exit 4; }

END=$(date +%s)
log "DONE 全部就绪，用时 $(( (END-START)/60 )) 分 $(( (END-START)%60 )) 秒。H3_ROOT=$ROOT"
log "下一步：等 Wan 首跑结束，再派 h3-ai035-5090.sh（同一 H3_ROOT）"
