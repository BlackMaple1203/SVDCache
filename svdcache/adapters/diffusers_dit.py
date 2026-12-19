"""Non-invasive plug-and-play SVD-Cache adapter for HuggingFace Diffusers DiT models."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import torch

from ..engine import SVDCacheEngine
from .base import SVDCacheHandle, extract_timestep_scalar, patch_diffusers_pipeline_call


def attach_diffusers_dit(
    model_or_pipe: Any,
    engine: SVDCacheEngine,
    default_steps: int = 50,
) -> SVDCacheHandle:
    """Attach SVD-Cache to a Diffusers ``DiTPipeline`` or ``DiTTransformer2DModel``."""
    is_pipe = hasattr(model_or_pipe, "transformer") and not hasattr(model_or_pipe, "transformer_blocks")
    transformer = model_or_pipe.transformer if is_pipe else model_or_pipe

    if not hasattr(transformer, "transformer_blocks"):
        raise TypeError(
            f"Expected DiTPipeline or DiTTransformer2DModel, got {model_or_pipe.__class__.__name__}."
        )

    restore_callbacks: List[Callable[[], None]] = []

    if is_pipe:
        restore_callbacks.append(patch_diffusers_pipeline_call(model_or_pipe, engine, default_steps=default_steps))

    orig_trans_forward = transformer.forward

    def _wrapped_trans_forward(*args: Any, **kwargs: Any) -> Any:
        hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        timestep = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        engine.begin_step(timestep=extract_timestep_scalar(timestep), probe=hidden_states)
        return orig_trans_forward(*args, **kwargs)

    transformer.forward = _wrapped_trans_forward
    restore_callbacks.append(lambda: setattr(transformer, "forward", orig_trans_forward))

    for idx, block in enumerate(transformer.transformer_blocks):
        orig_fwd = block.forward
        prefix = f"block.{idx}"

        def _make_dit_fwd(blk: Any, pfx: str, orig_fn: Callable):
            def _dit_forward(
                hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                encoder_hidden_states: Optional[torch.Tensor] = None,
                encoder_attention_mask: Optional[torch.Tensor] = None,
                timestep: Optional[torch.LongTensor] = None,
                cross_attention_kwargs: Optional[Dict[str, Any]] = None,
                class_labels: Optional[torch.LongTensor] = None,
                added_cond_kwargs: Optional[Dict[str, torch.Tensor]] = None,
            ) -> torch.Tensor:
                if getattr(blk, "norm_type", None) != "ada_norm_zero":
                    # Fallback for non-DiT BasicTransformerBlock variants
                    if engine.is_cache_step:
                        return hidden_states + engine.predict(f"{pfx}.delta")
                    out = orig_fn(
                        hidden_states=hidden_states,
                        attention_mask=attention_mask,
                        encoder_hidden_states=encoder_hidden_states,
                        encoder_attention_mask=encoder_attention_mask,
                        timestep=timestep,
                        cross_attention_kwargs=cross_attention_kwargs,
                        class_labels=class_labels,
                        added_cond_kwargs=added_cond_kwargs,
                    )
                    engine.record(f"{pfx}.delta", out - hidden_states)
                    return out

                if engine.is_cache_step:
                    _, gate_msa, _, _, gate_mlp = blk.norm1(
                        hidden_states, timestep, class_labels, hidden_dtype=hidden_states.dtype
                    )
                    hidden_states = (
                        hidden_states
                        + gate_msa.unsqueeze(1) * engine.predict(f"{pfx}.attn")
                        + gate_mlp.unsqueeze(1) * engine.predict(f"{pfx}.mlp")
                    )
                    if hidden_states.ndim == 4:
                        hidden_states = hidden_states.squeeze(1)
                    return hidden_states

                # Full step (matches diffusers BasicTransformerBlock for ada_norm_zero)
                norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.norm1(
                    hidden_states, timestep, class_labels, hidden_dtype=hidden_states.dtype
                )
                if blk.pos_embed is not None:
                    norm_hidden_states = blk.pos_embed(norm_hidden_states)

                ca_kwargs = cross_attention_kwargs.copy() if cross_attention_kwargs is not None else {}
                ca_kwargs.pop("gligen", None)

                attn_output = blk.attn1(
                    norm_hidden_states,
                    encoder_hidden_states=encoder_hidden_states if blk.only_cross_attention else None,
                    attention_mask=attention_mask,
                    **ca_kwargs,
                )
                engine.record(f"{pfx}.attn", attn_output)
                hidden_states = hidden_states + gate_msa.unsqueeze(1) * attn_output
                if hidden_states.ndim == 4:
                    hidden_states = hidden_states.squeeze(1)

                norm_hidden_states = blk.norm3(hidden_states)
                norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
                ff_output = blk.ff(norm_hidden_states)
                engine.record(f"{pfx}.mlp", ff_output)
                hidden_states = hidden_states + gate_mlp.unsqueeze(1) * ff_output
                if hidden_states.ndim == 4:
                    hidden_states = hidden_states.squeeze(1)
                return hidden_states

            return _dit_forward

        block.forward = _make_dit_fwd(block, prefix, orig_fwd)
        restore_callbacks.append(lambda b=block, f=orig_fwd: setattr(b, "forward", f))

    return SVDCacheHandle(engine=engine, restore_callbacks=restore_callbacks, adapter_name="diffusers_dit")
