#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wan 2.1 独立生成脚本 —— SDM 118《纸上旅人》G10 逐帧肢体动画小样
================================================================
测什么：阿刃挥刀（第 3 格·斩击冲击帧）——检验 Wan 2.1 生成的视频里，
手臂/肩膀/躯干是不是真的在逐帧转动（真肢体运动），而不是图层变形。
跑在哪：任何有 GPU 的地方都行 —— Kaggle 免费 T4 x2、Google Colab 免费 T4、
租的 4090。零付费路线优先（REN 2026-11-30 定）。**2026-12-01 改定：首跑验证走
AutoDL 按量 4090（见同目录 autodl-setup-4090.md），Kaggle/Colab 免费路线仍在
排队未出片。**国内下载模型走 HF 镜像（HF_ENDPOINT=https://hf-mirror.com），
下不动再换 ModelScope。
模型：Wan-AI/Wan2.1-T2V-1.3B，bf16，默认 1280x720、193 帧、24fps、约 8 秒。
提示词：取自 ai-manga-prompts 四格小样第 3 格 v2 细节标准版（带位置%/角度/数量/
帧数），改写为视频提示词，并显式写死“挥刀臂伸直、肩膀与躯干随挥刀转动、
步法移动”——这就是 G10 的验收点。
用法：
    pip install diffusers transformers accelerate imageio imageio-ffmpeg
    python3 wan21_aren_slash.py                      # 默认参数跑 8 秒 720p
    python3 wan21_aren_slash.py --low-vram           # 显存不够时降到 854x480
    python3 wan21_aren_slash.py --output out.mp4 --seed 42
Kaggle 笔记本同款代码已在 2026-11-30 验证过写法（仅卡排队未跑出片），
本脚本与笔记本 cell ② 同源，改动只在：独立文件＋参数化＋显存自检＋OOM 兜底。
"""

import argparse
import os
import sys

# ---------------------------------------------------------------- 提示词
# 第 3 格·斩击冲击帧 v2（细节标准版）改写的视频提示词。
# 关键：显式写死真实肢体运动 —— 挥刀臂伸直、肩膀与躯干随挥刀转动、步法移动、
# 衣袂与发丝随动作摆动。G10 验收就看这几点在逐帧里是不是真的动了。
DEFAULT_PROMPT = (
    "16:9 widescreen anime video, Demon Slayer style (style elements only, original characters): "
    "a young swordsman A Ren with spiky black hair, DARK grey-black eyes (not amber), a clean face "
    "with NO scar, wearing a dark blue hooded cloak with a round gold clasp, a rice-white V-neck "
    "shirt, a brown belt with a small rice-white five-petal paper flower at the waist, black baggy "
    "pants, white leg wraps, brown short boots, holding a rice-grey paper-textured old sword with "
    "three notches on the blade edge and a brown octagonal guard, no tassel. Low-angle shot, about "
    "20 degrees looking up, cold blue Taisho-era night. He swings his sword in one full horizontal "
    "slash: his sword arm extends straight, his shoulder and torso rotate visibly with the swing, "
    "his stance shifts, his robes and hair move with the motion. The blade's light blooms into a "
    "water-breathing fan: 16 groups of layered wave petals unfolding from lower-left to upper-right "
    "across two thirds of the frame, fan angle about 90 degrees, 20-30 foam bubbles, glowing "
    "outlines 2-3px wide. The ink demon opposite him shatters on impact, 15-20 ink-line fragments "
    "bursting apart, two forked cold-white crack-light eyes remaining (not round pupils, no face). "
    "The blade stays clearly visible across the frame, its edge glinting, contact point at about "
    "66 percent across and 45 percent down the frame with a brief white flash. "
    "Speed lines radiate along the blade only, 12-16 lines."
)

DEFAULT_NEGATIVE = (
    "modern clothing, deformed hands, plastic skin, extra people, text, watermark, "
    "photorealistic, 3d render, static image, no motion, blurry, low quality"
)

DEFAULT_MODEL = "Wan-AI/Wan2.1-T2V-1.3B"


def parse_args():
    p = argparse.ArgumentParser(description="Wan 2.1 T2V: A Ren slash sample (SDM-118 G10)")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="video prompt")
    p.add_argument("--negative", default=DEFAULT_NEGATIVE, help="negative prompt")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model id")
    p.add_argument("--width", type=int, default=1280, help="output width (default 1280)")
    p.add_argument("--height", type=int, default=720, help="output height (default 720)")
    p.add_argument("--frames", type=int, default=193, help="frame count, 193 = ~8s at 24fps")
    p.add_argument("--fps", type=int, default=24, help="output fps (default 24)")
    p.add_argument("--guidance", type=float, default=5.0, help="guidance scale (default 5.0)")
    p.add_argument("--steps", type=int, default=50, help="inference steps (default 50)")
    p.add_argument("--seed", type=int, default=None, help="random seed")
    p.add_argument("--output", default="aren-slash-wan21.mp4", help="output mp4 path")
    p.add_argument("--low-vram", action="store_true",
                   help="drop to 854x480 + CPU offload when VRAM is tight")
    return p.parse_args()


def gpu_check():
    """GPU 自检：无 GPU 直接停，不在 CPU 上硬跑（1.3B 模型 CPU 跑不动）。"""
    import torch

    if not torch.cuda.is_available():
        print("[GPU] no CUDA device found. This script needs a GPU "
              "(Kaggle T4 x2 / Colab T4 / rented 4090). Stop.", file=sys.stderr)
        sys.exit(1)
    name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[GPU] {name}, VRAM {total_gb:.1f} GB")
    return total_gb


def generate(args, width, height, use_offload):
    import torch
    from diffusers import WanPipeline

    print(f"[LOAD] model={args.model} dtype=bf16 offload={use_offload}")
    pipe = WanPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    if use_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    generator = None
    if args.seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(args.seed)

    print(f"[GEN] {width}x{height} frames={args.frames} fps={args.fps} "
          f"guidance={args.guidance} steps={args.steps} seed={args.seed}")
    out = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative,
        height=height,
        width=width,
        num_frames=args.frames,
        guidance_scale=args.guidance,
        num_inference_steps=args.steps,
        generator=generator,
    )
    return out.frames[0]


def save_mp4(frames, path, fps):
    import imageio.v2 as imageio

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264",
                            macro_block_size=None, quality=8) as w:
        for f in frames:
            w.append_data(f)
    print(f"[SAVE] {path} frames={len(frames)} fps={fps} "
          f"duration={len(frames) / fps:.2f}s")


def main():
    args = parse_args()
    vram_gb = gpu_check()

    width, height = args.width, args.height
    use_offload = args.low_vram
    if args.low_vram:
        width, height = 854, 480
        print("[MODE] low-vram: 854x480 + CPU offload")
    elif vram_gb < 12:
        # T4 是 15GB，一般够 720p；低于 12GB 的卡先降分辨率再试。
        width, height = 854, 480
        use_offload = True
        print(f"[MODE] VRAM {vram_gb:.1f}GB < 12GB: fallback 854x480 + CPU offload")

    try:
        frames = generate(args, width, height, use_offload)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() and (width, height) != (854, 480):
            print(f"[OOM] {width}x{height} OOM, retry at 854x480 + CPU offload")
            import torch
            torch.cuda.empty_cache()
            frames = generate(args, 854, 480, True)
            width, height = 854, 480
        else:
            raise

    save_mp4(frames, args.output, args.fps)
    print(f"DONE {args.output} {width}x{height} {len(frames)} frames "
          f"{args.fps}fps {len(frames) / args.fps:.2f}s")
    print("G10 验收：抽帧看挥刀臂/肩膀/躯干是否逐帧真动，刀身是否清晰横贯画面，"
          "扇面是否占画面约 2/3。")


if __name__ == "__main__":
    main()
