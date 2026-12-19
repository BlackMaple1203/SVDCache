"""Base handle and pipeline lifecycle helpers for SVD-Cache adapters."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch

from ..engine import SVDCacheEngine


class SVDCacheHandle:
    """Reversible handle returned by ``attach_svd_cache()``.

    Calling ``handle.detach()`` (or exiting a ``with attach_svd_cache(...) as handle:`` block)
    restores every patched method on the model/pipeline to its exact original implementation.
    """

    def __init__(
        self,
        engine: SVDCacheEngine,
        restore_callbacks: List[Callable[[], None]],
        adapter_name: str = "generic",
    ) -> None:
        self.engine = engine
        self._restore_callbacks = restore_callbacks
        self.adapter_name = adapter_name
        self._detached = False

    @property
    def detached(self) -> bool:
        return self._detached

    def detach(self) -> None:
        """Restore all patched modules/pipelines and clear ephemeral states."""
        if self._detached:
            return
        for cb in reversed(self._restore_callbacks):
            cb()
        self._restore_callbacks.clear()
        self.engine.end_generation()
        self._detached = True

    def __enter__(self) -> "SVDCacheHandle":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()

    def begin_generation(self, num_steps: int) -> None:
        self.engine.begin_generation(num_steps)

    def end_generation(self) -> None:
        self.engine.end_generation()

    @contextmanager
    def generation(self, num_steps: int) -> Iterator["SVDCacheHandle"]:
        """Context manager bracketing a single denoising trajectory when calling a model directly."""
        self.engine.begin_generation(num_steps)
        try:
            yield self
        finally:
            self.engine.end_generation()

    def save_basis(
        self,
        path: str,
        compact: bool = False,
        max_rank: Optional[int] = None,
        energy_cap: Optional[float] = None,
        min_rank: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save the fitted offline SVD basis to disk."""
        self.engine.save_basis(
            path,
            compact=compact,
            max_rank=max_rank,
            energy_cap=energy_cap,
            min_rank=min_rank,
            metadata=metadata,
        )

    def load_basis(self, path: str) -> None:
        """Load a precomputed SVD basis from disk."""
        self.engine.load_basis(path)

    def stats(self) -> Dict[str, Any]:
        """Return step counts, FLOPs speedup, active ranks, basis memory, and timing overhead."""
        s = self.engine.stats()
        s["adapter"] = self.adapter_name
        return s


def extract_timestep_scalar(timestep: Any) -> Optional[float]:
    if timestep is None:
        return None
    if isinstance(timestep, (int, float)):
        return float(timestep)
    if isinstance(timestep, torch.Tensor):
        if timestep.numel() == 0:
            return None
        return float(timestep.flatten()[0].item())
    return None


def patch_diffusers_pipeline_call(
    pipe: Any,
    engine: SVDCacheEngine,
    default_steps: int = 50,
) -> Callable[[], None]:
    """Wrap a Diffusers pipeline's ``__call__`` to manage ``begin_generation`` / ``end_generation``."""
    orig_call = pipe.__call__

    # Diffusers pipelines invoke __call__ via type(pipe).__call__ if accessed directly on instance;
    # to safely hook both `pipe(...)` and `pipe.__call__(...)`, we wrap the pipeline class method
    # only if needed or override via a thin dynamic subclass on the instance.
    orig_cls = pipe.__class__

    class _SVDCachePipelineProxy(orig_cls):  # type: ignore[misc, valid-type]
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            num_steps = kwargs.get("num_inference_steps", default_steps)
            if num_steps is None:
                num_steps = default_steps
            engine.begin_generation(int(num_steps))
            try:
                return super().__call__(*args, **kwargs)
            finally:
                engine.end_generation()

    _SVDCachePipelineProxy.__name__ = orig_cls.__name__
    _SVDCachePipelineProxy.__qualname__ = orig_cls.__qualname__
    pipe.__class__ = _SVDCachePipelineProxy

    def _restore() -> None:
        pipe.__class__ = orig_cls

    return _restore


def extract_probe_from_args(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Optional[torch.Tensor]:
    """Extract a lightweight tensor probe (timestep/hidden_states) for adaptive schedulers."""
    for key in ("temb", "timestep", "timesteps", "hidden_states"):
        val = kwargs.get(key)
        if isinstance(val, torch.Tensor):
            return val
    for a in args:
        if isinstance(a, torch.Tensor):
            return a
    return None
