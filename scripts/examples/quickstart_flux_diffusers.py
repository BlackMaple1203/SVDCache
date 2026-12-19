#!/usr/bin/env python3
"""Plug-and-play SVD-Cache example on HuggingFace Diffusers FluxPipeline.

Demonstrates:
  - 2-line attachment with any built-in predictor (foca, hicache, taylor, ema, ab, lagrange, speca, delta, reuse)
  - Single energy-threshold split OR multi-band heterogeneous rank routing
  - Uniform, TeaCache, or MagCache step scheduling
  - One-time offline reference basis export & cross-prompt reuse
"""

from __future__ import annotations

import argparse
import time

import torch
from diffusers import FluxPipeline

from svdcache import BandSpec, SVDCacheConfig, attach_svd_cache, list_predictors, list_schedulers


def main() -> None:
    parser = argparse.ArgumentParser(description="SVD-Cache Plug-and-Play on Diffusers FLUX")
    parser.add_argument("--model", type=str, default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--prompt", type=str, default="A red colored car parked on a rainy neon street.")
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)

    # Subspace & predictor configuration
    parser.add_argument("--mode", type=str, default="energy", choices=["energy", "multiband"])
    parser.add_argument("--energy_threshold", type=float, default=0.85)
    parser.add_argument("--principal_predictor", type=str, default="foca", choices=list_predictors())
    parser.add_argument("--residual_predictor", type=str, default="reuse", choices=list_predictors())

    # Scheduler configuration
    parser.add_argument("--scheduler", type=str, default="uniform", choices=list_schedulers())
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--first_enhance", type=int, default=3)
    parser.add_argument("--rel_l1_thresh", type=float, default=0.4)

    # One-time offline basis persistence
    parser.add_argument("--load_basis", type=str, default=None)
    parser.add_argument("--save_basis", type=str, default=None)
    parser.add_argument("--output", type=str, default="flux_svdcache.png")
    args = parser.parse_args()

    pipe = FluxPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda")

    if args.scheduler == "uniform":
        sched_kwargs = {"interval": args.interval, "first_enhance": args.first_enhance}
    elif args.scheduler == "teacache":
        sched_kwargs = {"rel_l1_thresh": args.rel_l1_thresh, "first_enhance": 2, "last_enhance": 1}
    elif args.scheduler == "magcache":
        sched_kwargs = {"mag_thresh": 0.12, "first_enhance": 2, "last_enhance": 1}
    else:
        sched_kwargs = {}

    if args.mode == "energy":
        cfg = SVDCacheConfig.from_energy_threshold(
            energy_threshold=args.energy_threshold,
            principal_predictor=args.principal_predictor,
            residual_predictor=args.residual_predictor,
            scheduler=args.scheduler,
            scheduler_kwargs=sched_kwargs,
            basis_path=args.load_basis,
            profile=True,
        )
    else:
        # Multi-band heterogeneous routing: different predictors for high/mid/low rank bands
        cfg = SVDCacheConfig(
            bands=[
                BandSpec(rank=(0, 16), predictor="hicache", predictor_kwargs={"order": 2, "sigma": 1.5}),
                BandSpec(rank=(16, 40), predictor="foca"),
                BandSpec(rank=(40, 64), predictor="ema", predictor_kwargs={"decay": 0.9}),
            ],
            residual_predictor=args.residual_predictor,
            scheduler=args.scheduler,
            scheduler_kwargs=sched_kwargs,
            basis_path=args.load_basis,
            profile=True,
        )

    with attach_svd_cache(pipe, cfg) as handle:
        gen = torch.Generator("cuda").manual_seed(args.seed)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        image = pipe(
            prompt=args.prompt,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_steps,
            guidance_scale=args.guidance,
            generator=gen,
        ).images[0]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        image.save(args.output)
        stats = handle.stats()
        print(f"Saved {args.output} in {dt:.2f}s | stats={stats}")

        if args.save_basis:
            handle.save_basis(args.save_basis, energy_cap=max(args.energy_threshold, 0.85), min_rank=64)
            print(f"Saved reusable offline SVD basis to {args.save_basis}")


if __name__ == "__main__":
    main()
