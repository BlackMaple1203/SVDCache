"""Polynomial forecasting predictors: TaylorSeer, HiCache (Scaled-Hermite), and Lagrange."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch

from ..config import StepContext
from ..svd import resolve_dtype
from . import Predictor, register_predictor


def _store(x: torch.Tensor, state_dtype: Optional[str]) -> torch.Tensor:
    dt = resolve_dtype(state_dtype, x.dtype)
    if x.device.type == "cpu" and dt == torch.float16:
        dt = torch.float32
    return x.detach().to(dtype=dt)


def _update_finite_differences(
    x: torch.Tensor,
    state: Dict[str, Any],
    ctx: StepContext,
    max_order: int,
    state_dtype: Optional[str],
) -> None:
    """Compute finite-difference temporal derivatives D^(0)..D^(max_order) across full steps."""
    prev_derivs: Dict[int, torch.Tensor] = state.get("derivs", {})
    dt = float(ctx.last_interval)

    new_derivs: Dict[int, torch.Tensor] = {0: x}
    for i in range(max_order):
        if i in prev_derivs:
            new_derivs[i + 1] = (new_derivs[i] - prev_derivs[i].float()) / dt
        else:
            break

    state["derivs"] = {k: _store(v, state_dtype) for k, v in new_derivs.items()}


@register_predictor("taylor")
class TaylorPredictor(Predictor):
    """Taylor expansion feature forecasting (TaylorSeer, Liu et al., ICCV 2025).

    Computes finite-difference derivatives ``D^(0), D^(1), ..., D^(order)`` across full
    steps and predicts at cached offset ``ds = step - last_full_step`` via:
        ``F_hat(t + ds) = sum_{n=0}^{order} (1 / n!) * D^(n) * (ds)^n``
    """

    def __init__(
        self,
        order: int = 2,
        damping: float = 1.0,
        state_dtype: Optional[str] = "bfloat16",
    ) -> None:
        if order < 0:
            raise ValueError(f"Taylor order must be >= 0, got {order}.")
        self.order = order
        self.damping = damping
        self.state_dtype = state_dtype

    def observe(self, x: torch.Tensor, state: Dict[str, Any], ctx: StepContext) -> None:
        _update_finite_differences(x, state, ctx, self.order, self.state_dtype)

    def predict(self, state: Dict[str, Any], ctx: StepContext) -> torch.Tensor:
        derivs: Dict[int, torch.Tensor] = state["derivs"]
        ds = float(ctx.steps_since_full)
        out = derivs[0].float()
        for n in range(1, len(derivs)):
            coeff = ((self.damping * ds) ** n) / math.factorial(n)
            out = out + coeff * derivs[n].float()
        return out


@register_predictor("hicache")
class HiCachePredictor(Predictor):
    """Scaled-Hermite polynomial feature forecasting (HiCache, Feng et al., arXiv:2508.16984).

    Replaces the monomial basis ``x^n`` in TaylorSeer with scaled probabilists' Hermite
    polynomials ``H_n(x; sigma) = sigma^(n/2) * He_n(x / sigma)``:
        ``F_hat(t + ds) = sum_{n=0}^{order} (1 / n!) * D^(n) * H_n(ds; sigma)``
    where ``He_0(u) = 1``, ``He_1(u) = u``, ``He_{n+1}(u) = u * He_n(u) - n * He_{n-1}(u)``.
    This orthogonal Gaussian-weighted basis suppresses high-order over-extrapolation at
    trajectory turning points.
    """

    def __init__(
        self,
        order: int = 2,
        sigma: float = 1.5,
        state_dtype: Optional[str] = "bfloat16",
    ) -> None:
        if order < 0:
            raise ValueError(f"HiCache order must be >= 0, got {order}.")
        if sigma <= 0.0:
            raise ValueError(f"HiCache contraction parameter sigma must be > 0, got {sigma}.")
        self.order = order
        self.sigma = sigma
        self.state_dtype = state_dtype

    @staticmethod
    def _scaled_hermite_values(x: float, max_n: int, sigma: float) -> List[float]:
        u = x / sigma
        he = [1.0]
        if max_n >= 1:
            he.append(u)
        for n in range(1, max_n):
            he.append(u * he[n] - n * he[n - 1])
        return [(sigma ** (0.5 * n)) * he[n] for n in range(max_n + 1)]

    def observe(self, x: torch.Tensor, state: Dict[str, Any], ctx: StepContext) -> None:
        _update_finite_differences(x, state, ctx, self.order, self.state_dtype)

    def predict(self, state: Dict[str, Any], ctx: StepContext) -> torch.Tensor:
        derivs: Dict[int, torch.Tensor] = state["derivs"]
        max_n = len(derivs) - 1
        ds = float(ctx.steps_since_full)
        h_vals = self._scaled_hermite_values(ds, max_n, self.sigma)
        out = derivs[0].float() * h_vals[0]
        for n in range(1, max_n + 1):
            out = out + (h_vals[n] / math.factorial(n)) * derivs[n].float()
        return out


@register_predictor("lagrange")
class LagrangePredictor(Predictor):
    """Exact variable-step Lagrange polynomial extrapolation over the last ``order + 1`` full steps.

    Unlike uniform finite-difference approximations, Lagrange interpolation evaluates the
    exact degree-``m`` interpolating polynomial through arbitrary non-uniform full-step
    indices ``s_0, ..., s_m``, making it well-suited for adaptive schedulers such as
    TeaCache or MagCache.
    """

    def __init__(
        self,
        order: int = 2,
        damping: float = 1.0,
        state_dtype: Optional[str] = "bfloat16",
    ) -> None:
        if order < 0:
            raise ValueError(f"Lagrange order must be >= 0, got {order}.")
        self.order = order
        self.damping = damping
        self.state_dtype = state_dtype

    def observe(self, x: torch.Tensor, state: Dict[str, Any], ctx: StepContext) -> None:
        pts: List = state.setdefault("points", [])
        pts.insert(0, (float(ctx.step), _store(x, self.state_dtype)))
        max_pts = self.order + 1
        if len(pts) > max_pts:
            del pts[max_pts:]

    def predict(self, state: Dict[str, Any], ctx: StepContext) -> torch.Tensor:
        pts = state["points"]
        if len(pts) == 1:
            return pts[0][1].float()

        s_last = pts[0][0]
        s_target = s_last + self.damping * (float(ctx.step) - s_last)
        m = len(pts)
        out = torch.zeros_like(pts[0][1], dtype=torch.float32)

        for i in range(m):
            si, xi = pts[i]
            basis = 1.0
            for j in range(m):
                if i == j:
                    continue
                sj = pts[j][0]
                denom = si - sj
                if abs(denom) < 1e-8:
                    continue
                basis *= (s_target - sj) / denom
            out = out + basis * xi.float()
        return out
