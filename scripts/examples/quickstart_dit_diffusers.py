#!/usr/bin/env python3
"""Plug-and-play SVD-Cache example on HuggingFace Diffusers DiTPipeline (facebook/DiT-XL-2-256)."""

from __future__ import annotations

import argparse
import time

import torch
from diffusers import DiTPipeline, DPMSolverMultistepScheduler

from svdcache import SVDCacheConfig, attach_svd_cache, list_predictors


def main() -> None:
    parser = argparse.ArgumentParser(description="SVD-Cache Plug-and-Play on Diffusers DiT-XL/2")
    parser.add_argument("--model", type=str, default="facebook/DiT-XL-2-256")
    parser.add_argument("--class_label", type=int, default=207, help="ImageNet class ID (207 = golden retriever)")
    parser.add_argument("--num_steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--energy_threshold", type=float, default=0.85)
    parser.add_argument("--principal_predictor", type=str, default="foca", choices=list_predictors())
    parser.add_argument("--residual_predictor", type=str, default="reuse", choices=list_predictors())
    parser.add_argument("--interval", type=int, default=4)
    parser.add_argument("--first_enhance", type=int, default=2)
    parser.add_argument("--load_basis", type=str, default=None)
    parser.add_argument("--save_basis", type=str, default=None)
    parser.add_argument("--output", type=str, default="dit_svdcache.png")
    args = parser.parse_args()

    pipe = DiTPipeline.from_pretrained(args.model, torch_dtype=torch.float16)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")

    cfg = SVDCacheConfig.from_energy_threshold(
        energy_threshold=args.energy_threshold,
        principal_predictor=args.principal_predictor,
        residual_predictor=args.residual_predictor,
        interval=args.interval,
        first_enhance=args.first_enhance,
        basis_path=args.load_basis,
        profile=True,
    )

    with attach_svd_cache(pipe, cfg) as handle:
        gen = torch.Generator("cuda").manual_seed(args.seed)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        image = pipe(
            class_labels=[args.class_label],
            num_inference_steps=args.num_steps,
            generator=gen,
        ).images[0]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        image.save(args.output)
        print(f"Saved {args.output} in {dt:.2f}s | stats={handle.stats()}")
        if args.save_basis:
            handle.save_basis(args.save_basis, energy_cap=0.95, min_rank=128)
            print(f"Saved reusable DiT SVD basis to {args.save_basis}")


if __name__ == "__main__":
    main()
