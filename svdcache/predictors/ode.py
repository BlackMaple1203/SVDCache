"""ODE-inspired multistep & calibrated predictors: FoCa, AB-Cache (Adams-Bashforth), SpeCa."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch

from ..config import StepContext
from ..svd import resolve_dtype
from . import Predictor, register_predictor
from .polynomial import _update_finite_differences


def _store(x: torch.Tensor, state_dtype: Optional[str]) -> torch.Tensor:
    dt = resolve_dtype(state_dtype, x.dtype)
    if x.device.type == "cpu" and dt == torch.float16:
        dt = torch.float32
    return x.detach().to(dtype=dt)


@register_predictor("foca")
class FoCaPredictor(Predictor):
    """Forecast-then-Calibrate ODE predictor (FoCa, Zheng et al., arXiv:2508.16211).

    Uses a BDF-2 forecast followed by a Heun calibration step:
        ``F_bdf2 = (4 * F_n - F_{n-1}) / 3``
        ``F_heun = 0.5 * (F_n + F_bdf2) = (7 * F_n - F_{n-1}) / 6``

    Supports two temporal update modes via ``mode``:
        - ``"stabilized"`` (default): applies BDF-2 + Heun on the first cached step after
          each full step and holds the calibrated forecast steady (or smoothly decays back
          to ``F_n`` if ``decay_steps=True``), matching the strong stability observed on
          FLUX.1-dev and HunyuanVideo.
        - ``"multistep"``: scales the BDF-2+Heun increment proportionally to the normalized
          step offset ``steps_since_full / last_interval`` (capped by ``max_ratio``).
    """

    def __init__(
        self,
        mode: str = "stabilized",
        max_ratio: float = 1.0,
        state_dtype: Optional[str] = "bfloat16",
    ) -> None:
        if mode not in ("stabilized", "multistep"):
            raise ValueError(f"Invalid FoCa mode '{mode}'. Expected 'stabilized' or 'multistep'.")
        self.mode = mode
        self.max_ratio = max_ratio
        self.state_dtype = state_dtype

    def observe(self, x: torch.Tensor, state: Dict[str, Any], ctx: StepContext) -> None:
        hist: List[torch.Tensor] = state.setdefault("history", [])
        hist.insert(0, _store(x, self.state_dtype))
        if len(hist) > 3:
            del hist[3:]

    def predict(self, state: Dict[str, Any], ctx: StepContext) -> torch.Tensor:
        hist: List[torch.Tensor] = state["history"]
        f_n = hist[0].float()
        if len(hist) < 2:
            return f_n
        f_nm1 = hist[1].float()

        # BDF-2 forecast + Heun calibration: F_out = 0.5 * (F_n + (4 F_n - F_{n-1}) / 3)
        f_pred = (4.0 * f_n - f_nm1) / 3.0
        f_heun = 0.5 * (f_n + f_pred)

        if self.mode == "stabilized":
            return f_heun

        # Multistep scaling by normalized offset within the interval
        ratio = min(float(ctx.steps_since_full) / float(ctx.last_interval), self.max_ratio)
        return f_n + ratio * (f_heun - f_n)


@register_predictor("ab")
class AdamsBashforthPredictor(Predictor):
    """Variable-step Adams-Bashforth linear multistep ODE predictor (AB-Cache, arXiv:2504.10540).

    Treats the feature trajectory as an ODE ``dF/ds = v(s)``, estimates feature velocities
    ``v_n = (F_n - F_{n-1}) / dt_n`` at full steps, and integrates forward over ``h = ds``
    using variable-step Adams-Bashforth of order 2 or 3:
        - AB-1 (1 velocity): ``F_n + h * v_n``
        - AB-2 (2 velocities): ``F_n + h * [(1 + h / (2 * dt)) * v_n - (h / (2 * dt)) * v_{n-1}]``
        - AB-3 (3 velocities, uniform fallback): ``F_n + h * (23/12 v_n - 16/12 v_{n-1} + 5/12 v_{n-2})``
    """

    def __init__(
        self,
        order: int = 2,
        damping: float = 0.5,
        state_dtype: Optional[str] = "bfloat16",
    ) -> None:
        if order not in (1, 2, 3):
            raise ValueError(f"Adams-Bashforth order must be 1, 2, or 3, got {order}.")
        self.order = order
        self.damping = damping
        self.state_dtype = state_dtype

    def observe(self, x: torch.Tensor, state: Dict[str, Any], ctx: StepContext) -> None:
        prev = state.get("last")
        vels: List = state.setdefault("vels", [])
        if prev is not None:
            dt = float(ctx.last_interval)
            v_cur = (x - prev.float()) / dt
            vels.insert(0, (dt, _store(v_cur, self.state_dtype)))
            if len(vels) > self.order:
                del vels[self.order :]
        state["last"] = _store(x, self.state_dtype)

    def predict(self, state: Dict[str, Any], ctx: StepContext) -> torch.Tensor:
        f_n = state["last"].float()
        vels: List = state.get("vels", [])
        if not vels:
            return f_n

        h = self.damping * float(ctx.steps_since_full)
        dt0, v0_s = vels[0]
        v0 = v0_s.float()

        if self.order == 1 or len(vels) == 1:
            return f_n + h * v0

        _, v1_s = vels[1]
        v1 = v1_s.float()
        if self.order == 2 or len(vels) == 2:
            # Exact variable-step AB-2 quadrature over [0, h]
            ratio = h / (2.0 * max(dt0, 1e-6))
            return f_n + h * ((1.0 + ratio) * v0 - ratio * v1)

        # AB-3 multistep combination
        _, v2_s = vels[2]
        v2 = v2_s.float()
        return f_n + h * ((23.0 / 12.0) * v0 - (16.0 / 12.0) * v1 + (5.0 / 12.0) * v2)


@register_predictor("speca")
class SpecaPredictor(Predictor):
    """Damped speculative Taylor predictor inspired by SpeCa (ACM MM 2025).

    Applies finite-difference Taylor forecasting with exponential decay ``gamma^(n * (ds - 1))``
    on higher-order terms (``n >= 1``) so speculative long-interval drafts remain bounded
    without oscillating.
    """

    def __init__(
        self,
        order: int = 2,
        gamma: float = 0.75,
        state_dtype: Optional[str] = "bfloat16",
    ) -> None:
        if order < 1:
            raise ValueError(f"Speca order must be >= 1, got {order}.")
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"Speca decay gamma must be in (0, 1], got {gamma}.")
        self.order = order
        self.gamma = gamma
        self.state_dtype = state_dtype

    def observe(self, x: torch.Tensor, state: Dict[str, Any], ctx: StepContext) -> None:
        _update_finite_differences(x, state, ctx, self.order, self.state_dtype)

    def predict(self, state: Dict[str, Any], ctx: StepContext) -> torch.Tensor:
        derivs: Dict[int, torch.Tensor] = state["derivs"]
        ds = float(ctx.steps_since_full)
        out = derivs[0].float()
        for n in range(1, len(derivs)):
            decay = self.gamma ** (n * max(0.0, ds - 1.0))
            coeff = decay * (ds ** n) / math.factorial(n)
            out = out + coeff * derivs[n].float()
        return out
