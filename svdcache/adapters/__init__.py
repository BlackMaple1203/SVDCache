"""Plug-and-play adapter dispatcher for Diffusers pipelines and generic PyTorch models."""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch

from ..config import SVDCacheConfig
from ..engine import SVDCacheEngine
from ..svd import BasisStore
from .base import SVDCacheHandle
from .diffusers_dit import attach_diffusers_dit
from .diffusers_flux import attach_diffusers_flux
from .diffusers_hunyuan import attach_diffusers_hunyuan
from .generic import TargetSpec, attach_generic


def _detect_adapter(model_or_pipe: Any) -> str:
    cls_name = model_or_pipe.__class__.__name__.lower()
    trans_name = (
        model_or_pipe.transformer.__class__.__name__.lower()
        if hasattr(model_or_pipe, "transformer") and model_or_pipe.transformer is not None
        else ""
    )
    combined = f"{cls_name} {trans_name}"
    if "flux" in combined:
        return "diffusers_flux"
    if "hunyuanvideo" in combined or "hunyuan" in combined:
        return "diffusers_hunyuan"
    if "dittransformer2d" in combined or "ditpipeline" in combined:
        return "diffusers_dit"
    return "generic"


def attach_svd_cache(
    model_or_pipe: Any,
    config: Optional[SVDCacheConfig] = None,
    *,
    adapter: str = "auto",
    target_modules: Optional[TargetSpec] = None,
    basis_store: Optional[BasisStore] = None,
    default_steps: int = 50,
    auto_step: bool = True,
    probe_fn: Optional[Callable[..., Optional[torch.Tensor]]] = None,
) -> SVDCacheHandle:
    """Attach SVD-Cache to a Diffusers pipeline, DiT transformer, or any PyTorch ``nn.Module``.

    Args:
        model_or_pipe: A HuggingFace Diffusers pipeline/transformer (``FluxPipeline``,
            ``FluxTransformer2DModel``, ``HunyuanVideoPipeline``, ``HunyuanVideoTransformer3DModel``,
            ``DiTPipeline``, ``DiTTransformer2DModel``) or any custom ``nn.Module``.
        config: ``SVDCacheConfig`` specifying subspace bands, per-band predictors, residual
            strategy, and step scheduler. Defaults to ``SVDCacheConfig.from_energy_threshold()``.
        adapter: ``"auto"`` (default), ``"diffusers_flux"``, ``"diffusers_hunyuan"``,
            ``"diffusers_dit"``, or ``"generic"``.
        target_modules: Required when using the ``"generic"`` adapter (module names, regexes,
            classes, or predicate).
        basis_store: Optional pre-populated :class:`BasisStore` to share across engines.
        default_steps: Fallback total denoising steps when pipeline caller omits
            ``num_inference_steps``.
        auto_step: For ``"generic"`` adapter, auto-advance step on each root forward pass.
        probe_fn: Optional custom probe extractor for adaptive schedulers.

    Returns:
        :class:`SVDCacheHandle` (call ``.detach()`` or use as a context manager to restore).
    """
    cfg = config if config is not None else SVDCacheConfig.from_energy_threshold()
    engine = SVDCacheEngine(cfg, basis_store=basis_store)

    chosen = adapter.lower()
    if chosen == "auto":
        chosen = "generic" if target_modules is not None else _detect_adapter(model_or_pipe)

    if chosen == "diffusers_flux":
        return attach_diffusers_flux(model_or_pipe, engine, default_steps=default_steps)
    if chosen == "diffusers_hunyuan":
        return attach_diffusers_hunyuan(model_or_pipe, engine, default_steps=default_steps)
    if chosen == "diffusers_dit":
        return attach_diffusers_dit(model_or_pipe, engine, default_steps=default_steps)
    if chosen == "generic":
        if target_modules is None:
            raise ValueError(
                f"Could not auto-detect a built-in Diffusers adapter for {model_or_pipe.__class__.__name__}. "
                "Pass `target_modules=[...]` (names, regexes, classes, or predicate) to use the generic adapter."
            )
        return attach_generic(
            model_or_pipe,
            engine,
            target_modules=target_modules,
            auto_step=auto_step,
            probe_fn=probe_fn,
        )

    raise ValueError(
        f"Unknown adapter '{adapter}'. Choose from 'auto', 'diffusers_flux', "
        "'diffusers_hunyuan', 'diffusers_dit', or 'generic'."
    )


__all__ = [
    "SVDCacheHandle",
    "attach_svd_cache",
    "attach_generic",
    "attach_diffusers_flux",
    "attach_diffusers_hunyuan",
    "attach_diffusers_dit",
]
