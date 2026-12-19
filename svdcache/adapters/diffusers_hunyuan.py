"""Non-invasive plug-and-play SVD-Cache adapter for HuggingFace Diffusers HunyuanVideo models."""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple

import torch

from ..engine import SVDCacheEngine
from .base import SVDCacheHandle, extract_timestep_scalar, patch_diffusers_pipeline_call


def attach_diffusers_hunyuan(
    model_or_pipe: Any,
    engine: SVDCacheEngine,
    default_steps: int = 50,
) -> SVDCacheHandle:
    """Attach SVD-Cache to a Diffusers ``HunyuanVideoPipeline`` or ``HunyuanVideoTransformer3DModel``."""
    is_pipe = hasattr(model_or_pipe, "transformer") and not hasattr(model_or_pipe, "transformer_blocks")
    transformer = model_or_pipe.transformer if is_pipe else model_or_pipe

    if not (hasattr(transformer, "transformer_blocks") and hasattr(transformer, "single_transformer_blocks")):
        raise TypeError(
            f"Expected HunyuanVideoPipeline or HunyuanVideoTransformer3DModel, got {model_or_pipe.__class__.__name__}."
        )

    restore_callbacks: List[Callable[[], None]] = []

    if is_pipe:
        restore_callbacks.append(patch_diffusers_pipeline_call(model_or_pipe, engine, default_steps=default_steps))

    orig_trans_forward = transformer.forward

    def _wrapped_trans_forward(*args: Any, **kwargs: Any) -> Any:
        timestep = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        pooled = kwargs.get("pooled_projections", args[3] if len(args) > 3 else None)
        probe = pooled if isinstance(pooled, torch.Tensor) else hidden_states
        engine.begin_step(timestep=extract_timestep_scalar(timestep), probe=probe)
        return orig_trans_forward(*args, **kwargs)

    transformer.forward = _wrapped_trans_forward
    restore_callbacks.append(lambda: setattr(transformer, "forward", orig_trans_forward))

    # Double-stream blocks (note Diffusers HunyuanVideo returns (hidden_states, encoder_hidden_states))
    for idx, block in enumerate(transformer.transformer_blocks):
        orig_fwd = block.forward
        prefix = f"double.{idx}"

        def _make_double_fwd(blk: Any, pfx: str):
            def _double_forward(
                hidden_states: torch.Tensor,
                encoder_hidden_states: torch.Tensor,
                temb: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                freqs_cis: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                *args: Any,
                **kwargs: Any,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                if engine.is_cache_step:
                    _, gate_msa, _, _, gate_mlp = blk.norm1(hidden_states, emb=temb)
                    _, c_gate_msa, _, _, c_gate_mlp = blk.norm1_context(encoder_hidden_states, emb=temb)

                    hidden_states = (
                        hidden_states
                        + engine.predict(f"{pfx}.img_attn") * gate_msa.unsqueeze(1)
                        + gate_mlp.unsqueeze(1) * engine.predict(f"{pfx}.img_mlp")
                    )
                    encoder_hidden_states = (
                        encoder_hidden_states
                        + engine.predict(f"{pfx}.txt_attn") * c_gate_msa.unsqueeze(1)
                        + c_gate_mlp.unsqueeze(1) * engine.predict(f"{pfx}.txt_mlp")
                    )
                    return hidden_states, encoder_hidden_states

                # Full step (matches diffusers HunyuanVideoTransformerBlock.forward)
                norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.norm1(
                    hidden_states, emb=temb
                )
                norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = (
                    blk.norm1_context(encoder_hidden_states, emb=temb)
                )

                attn_output, context_attn_output = blk.attn(
                    hidden_states=norm_hidden_states,
                    encoder_hidden_states=norm_encoder_hidden_states,
                    attention_mask=attention_mask,
                    image_rotary_emb=freqs_cis,
                )
                engine.record(f"{pfx}.img_attn", attn_output)
                engine.record(f"{pfx}.txt_attn", context_attn_output)

                hidden_states = hidden_states + attn_output * gate_msa.unsqueeze(1)
                encoder_hidden_states = encoder_hidden_states + context_attn_output * c_gate_msa.unsqueeze(1)

                norm_hidden_states = blk.norm2(hidden_states)
                norm_encoder_hidden_states = blk.norm2_context(encoder_hidden_states)
                norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
                norm_encoder_hidden_states = (
                    norm_encoder_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
                )

                ff_output = blk.ff(norm_hidden_states)
                context_ff_output = blk.ff_context(norm_encoder_hidden_states)
                engine.record(f"{pfx}.img_mlp", ff_output)
                engine.record(f"{pfx}.txt_mlp", context_ff_output)

                hidden_states = hidden_states + gate_mlp.unsqueeze(1) * ff_output
                encoder_hidden_states = encoder_hidden_states + c_gate_mlp.unsqueeze(1) * context_ff_output
                return hidden_states, encoder_hidden_states

            return _double_forward

        block.forward = _make_double_fwd(block, prefix)
        restore_callbacks.append(lambda b=block, f=orig_fwd: setattr(b, "forward", f))

    # Single-stream blocks (note Diffusers HunyuanVideo concatenates [hidden_states, encoder_hidden_states])
    for idx, block in enumerate(transformer.single_transformer_blocks):
        orig_fwd = block.forward
        key = f"single.{idx}.total"

        def _make_single_fwd(blk: Any, mod_key: str):
            def _single_forward(
                hidden_states: torch.Tensor,
                encoder_hidden_states: torch.Tensor,
                temb: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                *args: Any,
                **kwargs: Any,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                text_seq_length = encoder_hidden_states.shape[1]
                hidden_states = torch.cat([hidden_states, encoder_hidden_states], dim=1)
                residual = hidden_states

                if engine.is_cache_step:
                    _, gate = blk.norm(hidden_states, emb=temb)
                    proj_pred = engine.predict(mod_key)
                    hidden_states = residual + gate.unsqueeze(1) * proj_pred
                else:
                    norm_hidden_states, gate = blk.norm(hidden_states, emb=temb)
                    mlp_hidden_states = blk.act_mlp(blk.proj_mlp(norm_hidden_states))

                    norm_img, norm_txt = (
                        norm_hidden_states[:, :-text_seq_length, :],
                        norm_hidden_states[:, -text_seq_length:, :],
                    )
                    attn_output, context_attn_output = blk.attn(
                        hidden_states=norm_img,
                        encoder_hidden_states=norm_txt,
                        attention_mask=attention_mask,
                        image_rotary_emb=image_rotary_emb,
                    )
                    attn_output = torch.cat([attn_output, context_attn_output], dim=1)
                    proj_out = blk.proj_out(torch.cat([attn_output, mlp_hidden_states], dim=2))
                    engine.record(mod_key, proj_out)
                    hidden_states = residual + gate.unsqueeze(1) * proj_out

                hidden_states, encoder_hidden_states = (
                    hidden_states[:, :-text_seq_length, :],
                    hidden_states[:, -text_seq_length:, :],
                )
                return hidden_states, encoder_hidden_states

            return _single_forward

        block.forward = _make_single_fwd(block, key)
        restore_callbacks.append(lambda b=block, f=orig_fwd: setattr(b, "forward", f))

    return SVDCacheHandle(engine=engine, restore_callbacks=restore_callbacks, adapter_name="diffusers_hunyuan")
