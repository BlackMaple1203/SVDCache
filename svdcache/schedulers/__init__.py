"""Pluggable step schedulers controlling full vs. cached denoising steps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Type, Union

import torch


class StepScheduler(ABC):
    """Abstract base class deciding whether each denoising step is ``'full'`` or ``'cache'``."""

    name: str = "base"

    def reset(self, num_steps: int) -> None:
        """Reset per-generation scheduler state."""
        self.num_steps = num_steps

    @abstractmethod
    def decide(
        self,
        step: int,
        num_steps: int,
        probe: Optional[torch.Tensor] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Return ``'full'`` or ``'cache'`` for the current denoising step.

        Args:
            step: 0-indexed denoising step.
            num_steps: Total number of denoising steps.
            probe: Optional probe tensor (e.g., modulated input or timestep embedding) used
                by adaptive schedulers such as TeaCache or MagCache.
            extra: Optional adapter-supplied dictionary.
        """

    def observe_output(self, output: torch.Tensor, step: int) -> None:
        """Optional hook called after a step finishes with a representative output tensor."""


_SCHEDULER_REGISTRY: Dict[str, Type[StepScheduler]] = {}


def register_scheduler(name: str) -> Callable[[Type[StepScheduler]], Type[StepScheduler]]:
    """Class decorator to register a custom step scheduler by name."""
    key = name.lower().strip()

    def _decorator(cls: Type[StepScheduler]) -> Type[StepScheduler]:
        if not issubclass(cls, StepScheduler):
            raise TypeError(f"Registered scheduler '{name}' must subclass StepScheduler.")
        cls.name = key
        _SCHEDULER_REGISTRY[key] = cls
        return cls

    return _decorator


def list_schedulers() -> List[str]:
    """Return sorted names of all registered schedulers."""
    return sorted(_SCHEDULER_REGISTRY.keys())


def build_scheduler(
    spec: Union[str, StepScheduler, Type[StepScheduler], Callable[..., Union[str, bool]]],
    **kwargs: Any,
) -> StepScheduler:
    """Instantiate a ``StepScheduler`` from a registry name, class, instance, or callable."""
    if isinstance(spec, StepScheduler):
        return spec
    if isinstance(spec, type) and issubclass(spec, StepScheduler):
        return spec(**kwargs)
    if isinstance(spec, str):
        key = spec.lower().strip()
        if key not in _SCHEDULER_REGISTRY:
            raise KeyError(
                f"Unknown scheduler '{spec}'. Available schedulers: {list_schedulers()}."
            )
        return _SCHEDULER_REGISTRY[key](**kwargs)
    if callable(spec):
        return CustomMaskScheduler(predicate=spec)
    raise TypeError(f"Unsupported scheduler specification: {type(spec)!r}")


from . import adaptive as _adaptive  # noqa: E402, F401
from . import static as _static  # noqa: E402, F401

from .adaptive import MagCacheScheduler, TeaCacheScheduler  # noqa: E402
from .static import CustomMaskScheduler, UniformScheduler  # noqa: E402

__all__ = [
    "StepScheduler",
    "register_scheduler",
    "list_schedulers",
    "build_scheduler",
    "UniformScheduler",
    "CustomMaskScheduler",
    "TeaCacheScheduler",
    "MagCacheScheduler",
]
