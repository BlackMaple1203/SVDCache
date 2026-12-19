"""Basic caching & smoothing predictors: Reuse (FORA), Discard, EMA (SVD-Cache), Delta (Delta-DiT)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from ..config import StepContext
from ..svd import resolve_dtype
from . import Predictor, register_predictor


def _store(x: torch.Tensor, state_dtype: Optional[str]) -> torch.Tensor:
    dt = resolve_dtype(state_dtype, x.dtype)
    if x.device.type == "cpu" and dt == torch.float16:
        dt = torch.float32
    return x.detach().to(dtype=dt)


@register_predictor("reuse")
class ReusePredictor(Predictor):
    """Direct feature reuse (FORA, Selvaraju et al., 2024): ``F_hat = F_t``."""

    def __init__(self, state_dtype: Optional[str] = "bfloat16") -> None:
        self.state_dtype = state_dtype

    def observe(self, x: torch.Tensor, state: Dict[str, Any], ctx: StepContext) -> None:
        state["last"] = _store(x, self.state_dtype)

    def predict(self, state: Dict[str, Any], ctx: StepContext) -> torch.Tensor:
        return state["last"].float()


@register_predictor("discard")
class DiscardPredictor(Predictor):
    """Zero predictor (discards a subspace band or residual; useful for ablations)."""

    def observe(self, x: torch.Tensor, state: Dict[str, Any], ctx: StepContext) -> None:
        state["shape"] = x.shape
        state["device"] = x.device

    def predict(self, state: Dict[str, Any], ctx: StepContext) -> torch.Tensor:
        return torch.zeros(state["shape"], device=state["device"], dtype=torch.float32)


@register_predictor("ema")
class EMAPredictor(Predictor):
    """Exponential Moving Average predictor (SVD-Cache Paper Eq. 11).

    Supports three modes via ``mode``:
        - ``"cur_weighted"`` (default): ``F_hat = decay * F_t + (1 - decay) * F_hat_prev``
          (responsive smoothing without heavy historical lag).
        - ``"recursive"`` (literal Eq. 11): ``F_hat = decay * F_hat_prev + (1 - decay) * F_t``.
        - ``"extrap"`` (momentum extrapolation): ``F_hat = F_t + (1 - decay) * (F_t - F_hat_prev)``.
    """

    def __init__(
        self,
        decay: float = 0.9,
        mode: str = "cur_weighted",
        state_dtype: Optional[str] = "bfloat16",
    ) -> None:
        if not (0.0 <= decay <= 1.0):
            raise ValueError(f"EMA decay must be in [0, 1], got {decay}.")
        if mode not in ("cur_weighted", "recursive", "extrap"):
            raise ValueError(f"Invalid EMA mode '{mode}'.")
        self.decay = decay
        self.mode = mode
        self.state_dtype = state_dtype

    def observe(self, x: torch.Tensor, state: Dict[str, Any], ctx: StepContext) -> None:
        prev = state.get("ema")
        if prev is None:
            ema_val = x
            out_val = x
        else:
            prev_f = prev.float()
            if self.mode == "recursive":
                ema_val = self.decay * prev_f + (1.0 - self.decay) * x
                out_val = ema_val
            elif self.mode == "cur_weighted":
                ema_val = self.decay * x + (1.0 - self.decay) * prev_f
                out_val = ema_val
            else:  # extrap
                out_val = x + (1.0 - self.decay) * (x - prev_f)
                ema_val = self.decay * prev_f + (1.0 - self.decay) * x
        state["ema"] = _store(ema_val, self.state_dtype)
        state["out"] = _store(out_val, self.state_dtype)

    def predict(self, state: Dict[str, Any], ctx: StepContext) -> torch.Tensor:
        return state["out"].float()


@register_predictor("delta")
class DeltaPredictor(Predictor):
    """First-order damped delta predictor inspired by Delta-DiT (Chen et al., 2024).

    Extrapolates linearly from the two most recent full-step observations with an optional
    damping factor ``scale`` and horizon cap ``max_delta_steps``.
    """

    def __init__(
        self,
        scale: float = 0.5,
        max_delta_steps: Optional[float] = None,
        state_dtype: Optional[str] = "bfloat16",
    ) -> None:
        self.scale = scale
        self.max_delta_steps = max_delta_steps
        self.state_dtype = state_dtype

    def observe(self, x: torch.Tensor, state: Dict[str, Any], ctx: StepContext) -> None:
        prev = state.get("last")
        if prev is not None:
            dt = float(ctx.last_interval)
            vel = (x - prev.float()) / dt
            state["vel"] = _store(vel, self.state_dtype)
        state["last"] = _store(x, self.state_dtype)

    def predict(self, state: Dict[str, Any], ctx: StepContext) -> torch.Tensor:
        last = state["last"].float()
        vel = state.get("vel")
        if vel is None:
            return last
        ds = float(ctx.steps_since_full)
        if self.max_delta_steps is not None:
            ds = min(ds, float(self.max_delta_steps))
        return last + (self.scale * ds) * vel.float()
