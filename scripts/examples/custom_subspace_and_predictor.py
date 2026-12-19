#!/usr/bin/env python3
"""Custom subspace partitioning, custom @register_predictor, and generic nn.Module demo.

Runs directly on CPU or GPU with zero model downloads!
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

from svdcache import (
    BandSpec,
    Predictor,
    SVDCacheConfig,
    StepContext,
    attach_svd_cache,
    register_predictor,
)


# 1. Define & register your own custom predictor in 10 lines
@register_predictor("my_momentum_blend")
class MyMomentumBlendPredictor(Predictor):
    """Example custom predictor blending latest feature with damped velocity."""

    def __init__(self, alpha: float = 0.25) -> None:
        self.alpha = alpha

    def observe(self, x: torch.Tensor, state: Dict[str, Any], ctx: StepContext) -> None:
        prev = state.get("cur")
        if prev is not None:
            state["vel"] = (x - prev) / float(ctx.last_interval)
        state["cur"] = x.detach()

    def predict(self, state: Dict[str, Any], ctx: StepContext) -> torch.Tensor:
        cur = state["cur"]
        vel = state.get("vel")
        if vel is None:
            return cur
        return cur + self.alpha * float(ctx.steps_since_full) * vel


# 2. A minimal custom DiT-like PyTorch model (no Diffusers required!)
class ToyDiTBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


class ToyDiT(nn.Module):
    def __init__(self, depth: int = 4, dim: int = 64) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([ToyDiTBlock(dim) for _ in range(depth)])

    def forward(self, x: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        h = x + timestep.view(-1, 1, 1) * 0.01
        for blk in self.blocks:
            h = blk(h)
        return h


def main() -> None:
    torch.manual_seed(0)
    model = ToyDiT(depth=4, dim=64).eval()

    # 3. Mix built-in predictors, our registered predictor, AND an inline lambda predictor!
    inline_ema = lambda hist, ctx: hist[0] if len(hist) < 2 else 0.85 * hist[0] + 0.15 * hist[1]

    cfg = SVDCacheConfig(
        # Heterogeneous multi-band decomposition:
        #   ranks [0, 8)   -> HiCache (Scaled-Hermite)
        #   ranks [8, 20)  -> Custom registered predictor "my_momentum_blend"
        #   ranks [20, 32) -> Inline callable predictor
        #   residual       -> Direct reuse (exact coordinate-space fast path)
        bands=[
            BandSpec(rank=(0, 8), predictor="hicache", predictor_kwargs={"order": 2, "sigma": 1.5}),
            BandSpec(rank=(8, 20), predictor="my_momentum_blend", predictor_kwargs={"alpha": 0.2}),
            BandSpec(rank=(20, 32), predictor=inline_ema),
        ],
        residual_predictor="reuse",
        # Per-module override example: use energy threshold 0.85 + FoCa specifically on MLP layers
        module_overrides={
            r"\.mlp$": {
                "bands": [BandSpec(energy=(0.0, 0.85), predictor="foca")],
                "residual_predictor": "reuse",
            }
        },
        scheduler="uniform",
        scheduler_kwargs={"interval": 4, "first_enhance": 2},
        profile=True,
    )

    # 4. Non-invasively attach to all `.attn` and `.mlp` submodules via regex!
    with attach_svd_cache(model, cfg, target_modules=[r"\.attn$", r"\.mlp$"]) as handle:
        num_steps = 12
        x = torch.randn(1, 128, 64)
        with torch.no_grad(), handle.generation(num_steps):
            for step in range(num_steps):
                t = torch.tensor([1.0 - step / num_steps])
                x = model(x, timestep=t)

        print("Run complete! Output shape:", tuple(x.shape))
        print("Stats:", handle.stats())


if __name__ == "__main__":
    main()
