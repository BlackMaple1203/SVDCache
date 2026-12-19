"""Static step schedulers: Uniform interval (SVD-Cache / TaylorSeer / FORA) & Custom mask."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Optional, Set, Union

import torch

from . import StepScheduler, register_scheduler


@register_scheduler("uniform")
class UniformScheduler(StepScheduler):
    """Uniform interval step scheduler with warmup (``first_enhance``) and optional tail.

    Matches the exact step schedule used in SVD-Cache / TaylorSeer:
        - Steps ``0 .. first_enhance - 1`` are always ``"full"``.
        - Steps ``num_steps - last_enhance .. num_steps - 1`` are always ``"full"``.
        - In between, every ``interval``-th step after ``first_enhance - 1`` is ``"full"``.
    """

    def __init__(
        self,
        interval: int = 5,
        first_enhance: int = 3,
        last_enhance: int = 0,
    ) -> None:
        if interval < 1:
            raise ValueError(f"interval must be >= 1, got {interval}.")
        if first_enhance < 1:
            raise ValueError(f"first_enhance must be >= 1, got {first_enhance}.")
        if last_enhance < 0:
            raise ValueError(f"last_enhance must be >= 0, got {last_enhance}.")
        self.interval = interval
        self.first_enhance = first_enhance
        self.last_enhance = last_enhance
        self._last_full: int = -1

    def reset(self, num_steps: int) -> None:
        super().reset(num_steps)
        self._last_full = -1

    def decide(
        self,
        step: int,
        num_steps: int,
        probe: Optional[torch.Tensor] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        if self.interval == 1:
            self._last_full = step
            return "full"
        if step < self.first_enhance:
            self._last_full = step
            return "full"
        if self.last_enhance > 0 and step >= num_steps - self.last_enhance:
            self._last_full = step
            return "full"
        if self._last_full < 0 or (step - self._last_full) >= self.interval:
            self._last_full = step
            return "full"
        return "cache"


@register_scheduler("custom")
class CustomMaskScheduler(StepScheduler):
    """User-defined step schedule via explicit full-step indices, boolean mask, or callable."""

    def __init__(
        self,
        full_steps: Optional[Iterable[int]] = None,
        predicate: Optional[Callable[[int, int, Optional[Dict[str, Any]]], Union[str, bool]]] = None,
    ) -> None:
        if (full_steps is None) == (predicate is None):
            raise ValueError("Provide exactly one of `full_steps` or `predicate`.")
        self._full_steps: Optional[Set[int]] = set(full_steps) if full_steps is not None else None
        self._predicate = predicate

    def decide(
        self,
        step: int,
        num_steps: int,
        probe: Optional[torch.Tensor] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        if step == 0:
            return "full"
        if self._full_steps is not None:
            return "full" if step in self._full_steps else "cache"
        assert self._predicate is not None
        res = self._predicate(step, num_steps, extra)
        if isinstance(res, bool):
            return "full" if res else "cache"
        if res not in ("full", "cache"):
            raise ValueError(f"Custom scheduler predicate must return bool or 'full'/'cache', got {res!r}.")
        return res
