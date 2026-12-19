#!/usr/bin/env python3
"""Plug-and-play SVD-Cache example on HuggingFace Diffusers HunyuanVideoPipeline."""

from __future__ import annotations

import argparse
import time

import torch
from diffusers import HunyuanVideoPipeline, HunyuanVideoTransformer3DModel
from diffusers.utils import export_to_video

from svdcache import SVDCacheConfig, attach_svd_cache, list_predictors


def main() -> None:
    parser = argparse.ArgumentParser(description="SVD-Cache Plug-and-Play on Diffusers HunyuanVideo")
    parser.add_argument("--model", type=str, default="hunyuanvideo-community/HunyuanVideo")
    parser.add_argument("--prompt", type=str, default="A cat walks on the grass, realistic cinematic video.")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--num_frames", type=int, default=65)
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--energy_threshold", type=float, default=0.85)
    parser.add_argument("--principal_predictor", type=str, default="foca", choices=list_predictors())
    parser.add_argument("--load_basis", type=str, default=None)
    parser.add_argument("--save_basis", type=str, default=None)
    parser.add_argument("--output", type=str, default="hunyuan_svdcache.mp4")
    args = parser.parse_args()

    transformer = HunyuanVideoTransformer3DModel.from_pretrained(
        args.model, subfolder="transformer", torch_dtype=torch.bfloat16
    )
    pipe = HunyuanVideoPipeline.from_pretrained(
        args.model, transformer=transformer, torch_dtype=torch.float16
    )
    pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()

    cfg = SVDCacheConfig.from_energy_threshold(
        energy_threshold=args.energy_threshold,
        principal_predictor=args.principal_predictor,
        residual_predictor="reuse",
        interval=args.interval,
        first_enhance=1,
        basis_path=args.load_basis,
        profile=True,
    )

    with attach_svd_cache(pipe, cfg) as handle:
        t0 = time.perf_counter()
        video = pipe(
            prompt=args.prompt,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            num_inference_steps=args.num_steps,
            generator=torch.Generator("cpu").manual_seed(42),
        ).frames[0]
        dt = time.perf_counter() - t0

        export_to_video(video, args.output, fps=24)
        print(f"Saved {args.output} in {dt:.2f}s | stats={handle.stats()}")
        if args.save_basis:
            handle.save_basis(args.save_basis)
            print(f"Saved reusable HunyuanVideo SVD basis to {args.save_basis}")


if __name__ == "__main__":
    main()
