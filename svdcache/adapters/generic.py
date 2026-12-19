"""Generic, model-agnostic nn.Module adapter for plug-and-play SVD-Cache."""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple, Type, Union

import torch
import torch.nn as nn

from ..engine import SVDCacheEngine
from .base import SVDCacheHandle, extract_probe_from_args, extract_timestep_scalar

TargetSpec = Union[
    str,
    re.Pattern,
    Type[nn.Module],
    Callable[[str, nn.Module], bool],
    Sequence[Union[str, re.Pattern, Type[nn.Module]]],
]


def _match_targets(
    model: nn.Module,
    target_modules: TargetSpec,
) -> List[Tuple[str, nn.Module]]:
    """Select submodules matching name/regex/class/predicate specifications."""
    matched: List[Tuple[str, nn.Module]] = []

    if callable(target_modules) and not isinstance(target_modules, type):
        for name, mod in model.named_modules():
            if name and target_modules(name, mod):
                matched.append((name, mod))
        return matched

    specs = (
        list(target_modules)
        if isinstance(target_modules, (list, tuple, set))
        else [target_modules]
    )
    compiled_patterns: List[re.Pattern] = []
    exact_names: set = set()
    target_types: List[Type[nn.Module]] = []

    for sp in specs:
        if isinstance(sp, str):
            exact_names.add(sp)
            compiled_patterns.append(re.compile(sp))
        elif isinstance(sp, re.Pattern):
            compiled_patterns.append(sp)
        elif isinstance(sp, type) and issubclass(sp, nn.Module):
            target_types.append(sp)
        else:
            raise TypeError(f"Unsupported target_modules entry: {sp!r}")

    type_tuple = tuple(target_types)
    for name, mod in model.named_modules():
        if not name:
            continue
        is_hit = (
            (name in exact_names)
            or (type_tuple and isinstance(mod, type_tuple))
            or any(p.search(name) for p in compiled_patterns)
        )
        if is_hit:
            matched.append((name, mod))

    return matched


def attach_generic(
    model: nn.Module,
    engine: SVDCacheEngine,
    target_modules: TargetSpec,
    auto_step: bool = True,
    probe_fn: Optional[Callable[..., Optional[torch.Tensor]]] = None,
) -> SVDCacheHandle:
    """Attach SVD-Cache to arbitrary submodules of any PyTorch ``nn.Module``.

    On ``full`` steps, each matched submodule executes normally and records its output
    tensor(s) into ``engine``. On ``cache`` steps, the submodule's ``forward`` is skipped
    entirely (zero compute) and replaced by ``engine.predict(key)``.

    Args:
        model: Root PyTorch model (e.g., any custom DiT / Transformer / UNet).
        engine: Configured ``SVDCacheEngine``.
        target_modules: Submodule names, regex patterns, ``nn.Module`` subclasses, or a
            predicate ``(name, module) -> bool`` selecting which modules to cache.
        auto_step: If True, wraps ``model.forward`` to automatically call
            ``engine.begin_step()`` at the start of each root forward pass.
        probe_fn: Optional function ``(*args, **kwargs) -> Optional[Tensor]`` extracting a
            probe tensor for adaptive schedulers (TeaCache / MagCache).

    Returns:
        A reversible :class:`SVDCacheHandle`.
    """
    targets = _match_targets(model, target_modules)
    if not targets:
        raise ValueError(
            f"target_modules={target_modules!r} matched 0 submodules in {model.__class__.__name__}."
        )

    restore_callbacks: List[Callable[[], None]] = []

    if auto_step:
        orig_root_forward = model.forward

        def _wrapped_root_forward(*args: Any, **kwargs: Any) -> Any:
            probe = probe_fn(*args, **kwargs) if probe_fn is not None else extract_probe_from_args(args, kwargs)
            ts = extract_timestep_scalar(kwargs.get("timestep", kwargs.get("timesteps")))
            engine.begin_step(timestep=ts, probe=probe)
            return orig_root_forward(*args, **kwargs)

        model.forward = _wrapped_root_forward  # type: ignore[method-assign]
        restore_callbacks.append(lambda: setattr(model, "forward", orig_root_forward))

    for mod_name, mod in targets:
        orig_fwd = mod.forward
        base_key = mod_name

        def _make_wrapped(orig_fn: Callable, key: str):
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                if engine.is_cache_step:
                    out_spec = engine.context.extra.get(f"__out_spec__{key}")
                    # Fall back to stored metadata on wrapper
                    meta = getattr(_wrapped, "_svd_out_meta", None)
                    if meta == "tensor":
                        return engine.predict(key)
                    if isinstance(meta, tuple):
                        return tuple(
                            engine.predict(f"{key}.out{idx}") if is_t else val
                            for idx, (is_t, val) in enumerate(meta)
                        )
                    return engine.predict(key)

                out = orig_fn(*args, **kwargs)
                if isinstance(out, torch.Tensor):
                    _wrapped._svd_out_meta = "tensor"
                    engine.record(key, out)
                    return out
                if isinstance(out, tuple):
                    meta_items = []
                    for idx, elem in enumerate(out):
                        if isinstance(elem, torch.Tensor):
                            engine.record(f"{key}.out{idx}", elem)
                            meta_items.append((True, None))
                        else:
                            meta_items.append((False, elem))
                    _wrapped._svd_out_meta = tuple(meta_items)
                    return out
                # Non-tensor output: leave untouched
                return out

            _wrapped._svd_out_meta = None
            return _wrapped

        mod.forward = _make_wrapped(orig_fwd, base_key)  # type: ignore[method-assign]
        restore_callbacks.append(lambda m=mod, f=orig_fwd: setattr(m, "forward", f))

    return SVDCacheHandle(engine=engine, restore_callbacks=restore_callbacks, adapter_name="generic")
