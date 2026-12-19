"""Adaptive caching step schedulers: TeaCache (CVPR 2025) and MagCache (2025)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import torch

from . import StepScheduler, register_scheduler


@register_scheduler("teacache")
class TeaCacheScheduler(StepScheduler):
    """Timestep-Embedding-Aware adaptive scheduler (TeaCache, Liu et al., CVPR 2025).

    Tracks the relative L1 change between consecutive step probes (e.g., modulated inputs
    or timestep embeddings):
        ``rel_l1 = ||probe_t - probe_{t-1}||_1 / (||probe_{t-1}||_1 + eps)``
    Optionally applies a polynomial rescaling ``poly(rel_l1)`` (calibrated offline per model)
    and accumulates the rescaled distance. Whenever the accumulated distance reaches
    ``rel_l1_thresh`` (or ``max_consecutive_cache`` is reached), a ``"full"`` step is run
    and the accumulator resets to zero.
    """

    # Default FLUX.1-dev polynomial coefficients from ali-vilab/TeaCache
    FLUX_POLY_COEFFS = (4.98651651e02, -2.83781631e02, 5.58554382e01, -3.82021401e00, 2.64230861e-01)

    def __init__(
        self,
        rel_l1_thresh: float = 0.4,
        poly_coeffs: Optional[Sequence[float]] = None,
        first_enhance: int = 2,
        last_enhance: int = 1,
        max_consecutive_cache: int = 6,
    ) -> None:
        self.rel_l1_thresh = rel_l1_thresh
        self.poly_coeffs = tuple(poly_coeffs) if poly_coeffs is not None else None
        self.first_enhance = first_enhance
        self.last_enhance = last_enhance
        self.max_consecutive_cache = max_consecutive_cache
        self._prev_probe: Optional[torch.Tensor] = None
        self._accum_dist: float = 0.0
        self._consec_cache: int = 0

    def reset(self, num_steps: int) -> None:
        super().reset(num_steps)
        self._prev_probe = None
        self._accum_dist = 0.0
        self._consec_cache = 0

    def _rescale(self, raw_dist: float) -> float:
        if self.poly_coeffs is None:
            return raw_dist
        # Horner's rule: c_0 * x^d + c_1 * x^(d-1) + ... + c_d
        val = 0.0
        for c in self.poly_coeffs:
            val = val * raw_dist + float(c)
        return max(0.0, val)

    def decide(
        self,
        step: int,
        num_steps: int,
        probe: Optional[torch.Tensor] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        cur_probe = probe.detach().float() if probe is not None else None

        force_full = (
            step < self.first_enhance
            or (self.last_enhance > 0 and step >= num_steps - self.last_enhance)
            or cur_probe is None
            or self._prev_probe is None
        )

        if force_full:
            self._prev_probe = cur_probe
            self._accum_dist = 0.0
            self._consec_cache = 0
            return "full"

        rel_l1 = float(
            (cur_probe - self._prev_probe).abs().mean().item()
            / (self._prev_probe.abs().mean().item() + 1e-8)
        )
        self._prev_probe = cur_probe
        self._accum_dist += self._rescale(rel_l1)

        if self._accum_dist >= self.rel_l1_thresh or self._consec_cache >= self.max_consecutive_cache:
            self._accum_dist = 0.0
            self._consec_cache = 0
            return "full"

        self._consec_cache += 1
        return "cache"


@register_scheduler("magcache")
class MagCacheScheduler(StepScheduler):
    """Magnitude-Aware adaptive caching scheduler (MagCache, Ma et al., arXiv:2506.09045).

    Exploits the monotonic magnitude decay law of consecutive DiT residual outputs:
    monitors the L2-norm ratio ``r_t = ||probe_t||_2 / (||probe_{t-1}||_2 + eps)`` and
    accumulates magnitude drift ``|1 - prod(r)|`` (or relative norm change). Runs a
    ``"full"`` step whenever accumulated magnitude drift exceeds ``mag_thresh`` or
    ``max_consecutive_cache`` is reached.
    """

    def __init__(
        self,
        mag_thresh: float = 0.12,
        first_enhance: int = 2,
        last_enhance: int = 1,
        max_consecutive_cache: int = 6,
    ) -> None:
        self.mag_thresh = mag_thresh
        self.first_enhance = first_enhance
        self.last_enhance = last_enhance
        self.max_consecutive_cache = max_consecutive_cache
        self._prev_norm: Optional[float] = None
        self._cum_ratio: float = 1.0
        self._consec_cache: int = 0

    def reset(self, num_steps: int) -> None:
        super().reset(num_steps)
        self._prev_norm = None
        self._cum_ratio = 1.0
        self._consec_cache = 0

    def decide(
        self,
        step: int,
        num_steps: int,
        probe: Optional[torch.Tensor] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        cur_norm = float(torch.linalg.vector_norm(probe.detach().float()).item()) if probe is not None else None

        force_full = (
            step < self.first_enhance
            or (self.last_enhance > 0 and step >= num_steps - self.last_enhance)
            or cur_norm is None
            or self._prev_norm is None
        )

        if force_full:
            self._prev_norm = cur_norm
            self._cum_ratio = 1.0
            self._consec_cache = 0
            return "full"

        ratio = cur_norm / (self._prev_norm + 1e-8)
        self._prev_norm = cur_norm
        self._cum_ratio *= ratio
        drift = abs(1.0 - self._cum_ratio)

        if drift >= self.mag_thresh or self._consec_cache >= self.max_consecutive_cache:
            self._cum_ratio = 1.0
            self._consec_cache = 0
            return "full"

        self._consec_cache += 1
        return "cache"
