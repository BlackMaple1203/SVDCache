#!/usr/bin/env python3
"""Zero-download benchmark comparing ALL built-in predictors on synthetic DiT trajectories.

Simulates the core empirical phenomenon of SVD-Cache (Fig. 1(a) of the paper):
  - Low-rank principal subspace evolves smoothly over denoising steps (polynomial / cosine).
  - High-frequency orthogonal residual oscillates rapidly with step-to-step noise.

Compares full-space prediction vs. subspace-aware SVD-Cache across all 10 built-in predictors!
"""

from __future__ import annotations

import math
import torch

from svdcache import BandSpec, SVDCacheConfig, SVDCacheEngine, list_predictors


def make_synthetic_trajectory(num_steps: int = 50, n_tokens: int = 256, dim: int = 128, true_rank: int = 16):
    g = torch.Generator().manual_seed(42)
    # Fixed orthonormal principal directions V_p (dim x true_rank) and residual basis V_r
    q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g))
    v_p = q[:, :true_rank]
    v_r = q[:, true_rank:]

    # Spatial patterns U_p (n_tokens x true_rank) and base residual pattern
    u_p = torch.randn(n_tokens, true_rank, generator=g)
    r_base = torch.randn(n_tokens, dim - true_rank, generator=g) * 0.12

    # Singular-value decay profile
    scales = torch.linspace(4.0, 0.8, steps=true_rank)
    freqs = torch.linspace(0.5, 2.5, steps=true_rank)

    traj = []
    for s in range(num_steps):
        tau = s / max(1, num_steps - 1)
        # Smoothly evolving principal coordinates
        coeff = scales * (1.0 + 0.6 * torch.sin(math.pi * freqs * tau) + 0.3 * (tau ** 2))
        f_principal = (u_p * coeff[None, :]) @ v_p.T
        # Oscillatory high-frequency residual around a stable mean (cannot be extrapolated smoothly!)
        osc = 0.05 * torch.randn(n_tokens, dim - true_rank, generator=g)
        f_residual = (r_base + osc) @ v_r.T
        traj.append(f_principal + f_residual)
    return traj


def eval_config(traj, cfg: SVDCacheConfig) -> float:
    engine = SVDCacheEngine(cfg)
    engine.begin_generation(len(traj))
    errs = []
    for step, feat in enumerate(traj):
        stype = engine.begin_step(step=step, num_steps=len(traj))
        if stype == "full":
            engine.record("layer0", feat)
        else:
            pred = engine.predict("layer0")
            rel_err = torch.linalg.norm(pred - feat) / (torch.linalg.norm(feat) + 1e-8)
            errs.append(float(rel_err.item()))
    return sum(errs) / max(1, len(errs))


def main() -> None:
    traj = make_synthetic_trajectory(num_steps=50)
    interval = 5

    print(f"Registered predictors: {list_predictors()}\n")
    print(f"{'Configuration':46s} | {'Mean Rel L2 Error (N=5)':>24s}")
    print("-" * 75)

    # Full-space baselines (no SVD split: bands=[])
    for name, kw in [
        ("Full-space Reuse (FORA)", {"residual_predictor": "reuse"}),
        ("Full-space TaylorSeer (O=2)", {"residual_predictor": "taylor", "residual_predictor_kwargs": {"order": 2}}),
        ("Full-space HiCache (O=2, sigma=1.5)", {"residual_predictor": "hicache", "residual_predictor_kwargs": {"order": 2, "sigma": 1.5}}),
        ("Full-space FoCa", {"residual_predictor": "foca"}),
    ]:
        cfg = SVDCacheConfig(
            bands=[],
            scheduler="uniform",
            scheduler_kwargs={"interval": interval, "first_enhance": 3},
            **kw,
        )
        print(f"{name:46s} | {eval_config(traj, cfg):24.5f}")

    print("-" * 75)

    # Subspace-aware SVD-Cache (tau=0.85 + residual reuse) across all predictors!
    for pred_name in ["reuse", "ema", "delta", "foca", "taylor", "hicache", "ab", "lagrange", "speca"]:
        cfg = SVDCacheConfig.from_energy_threshold(
            energy_threshold=0.85,
            principal_predictor=pred_name,
            residual_predictor="reuse",
            interval=interval,
            first_enhance=3,
        )
        print(f"{f'SVD-Cache (tau=0.85, {pred_name} + reuse)':46s} | {eval_config(traj, cfg):24.5f}")

    # Multi-band heterogeneous example
    cfg_mb = SVDCacheConfig(
        bands=[
            BandSpec(rank=(0, 8), predictor="hicache", predictor_kwargs={"order": 2, "sigma": 1.5}),
            BandSpec(rank=(8, 16), predictor="foca"),
        ],
        residual_predictor="reuse",
        scheduler="uniform",
        scheduler_kwargs={"interval": interval, "first_enhance": 3},
    )
    print(f"{'SVD-Cache Multi-Band (hicache + foca + reuse)':46s} | {eval_config(traj, cfg_mb):24.5f}")


if __name__ == "__main__":
    main()
