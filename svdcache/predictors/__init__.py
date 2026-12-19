"""Pluggable subspace predictor interface and registry.

Any forecasting or caching strategy (built-in or user-defined) implements two clean
hooks:
    - ``observe(x, state, ctx)`` on full computation steps.
    - ``predict(state, ctx)`` on cached steps.

Because SVD-Cache calls ``observe`` / ``predict`` on low-rank coordinates ``C_band``
(shape ``[N, k_band]``) or on the residual ``R`` (shape ``[N, D]``), **every** predictor
automatically works on any subspace band, on the residual, or on full features without
needing any model-specific code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Type, Union

import torch

from ..config import StepContext


class Predictor(ABC):
    """Abstract base class for subspace feature predictors."""

    name: str = "base"

    @abstractmethod
    def observe(
        self,
        x: torch.Tensor,
        state: Dict[str, Any],
        ctx: StepContext,
    ) -> None:
        """Record a freshly computed feature/coordinate tensor on a full step.

        Args:
            x: Tensor of shape ``(N, K)`` in float32.
            state: Mutable per-(module, band) state dict owned exclusively by this
                predictor instance. Reset automatically at the start of each generation.
            ctx: Step metadata (step index, history of full steps, timestep, etc.).
        """

    @abstractmethod
    def predict(
        self,
        state: Dict[str, Any],
        ctx: StepContext,
    ) -> torch.Tensor:
        """Forecast the feature/coordinate tensor on a cached step.

        Args:
            state: Per-(module, band) state dict populated by prior ``observe`` calls.
            ctx: Step metadata including ``ctx.steps_since_full`` and ``ctx.last_interval``.

        Returns:
            Predicted tensor with the same shape as observed ``x`` (float32).
        """


class CallablePredictor(Predictor):
    """Wraps a plain user function ``fn(state, ctx) -> Tensor`` or ``(observe_fn, predict_fn)``.

    For maximum convenience, if a single callable ``fn(history, ctx) -> Tensor`` is passed,
    ``history`` is a list of past observed tensors ``[x_latest, x_prev, ...]`` (most recent first).
    """

    name = "custom_callable"

    def __init__(
        self,
        fn: Callable[..., torch.Tensor],
        max_history: int = 4,
    ) -> None:
        self.fn = fn
        self.max_history = max_history

    def observe(self, x: torch.Tensor, state: Dict[str, Any], ctx: StepContext) -> None:
        hist = state.setdefault("history", [])
        hist.insert(0, x.detach())
        if len(hist) > self.max_history:
            del hist[self.max_history :]

    def predict(self, state: Dict[str, Any], ctx: StepContext) -> torch.Tensor:
        hist = state.get("history", [])
        if not hist:
            raise RuntimeError("CallablePredictor.predict called before any observe().")
        return self.fn(hist, ctx)


_PREDICTOR_REGISTRY: Dict[str, Type[Predictor]] = {}


def register_predictor(name: str) -> Callable[[Type[Predictor]], Type[Predictor]]:
    """Class decorator to register a custom subspace predictor by name.

    Example:
        >>> @register_predictor("my_linear")
        ... class MyLinearPredictor(Predictor):
        ...     def observe(self, x, state, ctx): ...
        ...     def predict(self, state, ctx): ...
    """
    key = name.lower().strip()

    def _decorator(cls: Type[Predictor]) -> Type[Predictor]:
        if not issubclass(cls, Predictor):
            raise TypeError(f"Registered predictor '{name}' must subclass Predictor.")
        cls.name = key
        _PREDICTOR_REGISTRY[key] = cls
        return cls

    return _decorator


def list_predictors() -> List[str]:
    """Return sorted names of all registered predictors."""
    return sorted(_PREDICTOR_REGISTRY.keys())


def build_predictor(
    spec: Union[str, Predictor, Type[Predictor], Callable[..., torch.Tensor]],
    **kwargs: Any,
) -> Predictor:
    """Instantiate a ``Predictor`` from a registry name, class, instance, or plain callable."""
    if isinstance(spec, Predictor):
        return spec
    if isinstance(spec, type) and issubclass(spec, Predictor):
        return spec(**kwargs)
    if isinstance(spec, str):
        key = spec.lower().strip()
        if key not in _PREDICTOR_REGISTRY:
            raise KeyError(
                f"Unknown predictor '{spec}'. Available predictors: {list_predictors()}. "
                "Register custom predictors with @register_predictor('name')."
            )
        return _PREDICTOR_REGISTRY[key](**kwargs)
    if callable(spec):
        return CallablePredictor(spec, **kwargs)
    raise TypeError(f"Unsupported predictor specification: {type(spec)!r}")


# Import built-in predictors to populate the registry
from . import basic as _basic  # noqa: E402, F401
from . import ode as _ode  # noqa: E402, F401
from . import polynomial as _polynomial  # noqa: E402, F401

from .basic import DeltaPredictor, DiscardPredictor, EMAPredictor, ReusePredictor  # noqa: E402
from .ode import AdamsBashforthPredictor, FoCaPredictor, SpecaPredictor  # noqa: E402
from .polynomial import HiCachePredictor, LagrangePredictor, TaylorPredictor  # noqa: E402

__all__ = [
    "Predictor",
    "CallablePredictor",
    "register_predictor",
    "list_predictors",
    "build_predictor",
    "ReusePredictor",
    "DiscardPredictor",
    "EMAPredictor",
    "DeltaPredictor",
    "TaylorPredictor",
    "HiCachePredictor",
    "LagrangePredictor",
    "FoCaPredictor",
    "AdamsBashforthPredictor",
    "SpecaPredictor",
]
