"""Non-invasive plug-and-play SVD-Cache adapter for HuggingFace Diffusers FLUX models."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from ..engine import SVDCacheEngine
from .base import SVDCacheHandle, extract_timestep_scalar, patch_diffusers_pipeline_call


def attach_diffusers_flux(
    model_or_pipe: Any,
    engine: SVDCacheEngine,
    default_steps: int = 50,
) -> SVDCacheHandle:
    """Attach SVD-Cache to a Diffusers ``FluxPipeline`` or ``FluxTransformer2DModel``.

    Hooks the exact residual branches of ``FluxTransformerBlock`` (``img_attn``, ``img_mlp``,
    ``txt_attn``, ``txt_mlp``) and ``FluxSingleTransformerBlock`` (``total``) without
    modifying or copying any Diffusers source code. On cached steps, joint attention and
    feed-forward layers are completely bypassed while AdaLN modulation gates are preserved.
    """
    is_pipe = hasattr(model_or_pipe, "transformer") and not hasattr(model_or_pipe, "transformer_blocks")
    transformer = model_or_pipe.transformer if is_pipe else model_or_pipe

    if not (hasattr(transformer, "transformer_blocks") and hasattr(transformer, "single_transformer_blocks")):
        raise TypeError(
            f"Expected FluxPipeline or FluxTransformer2DModel, got {model_or_pipe.__class__.__name__}."
        )

    restore_callbacks: List[Callable[[], None]] = []

    if is_pipe:
        restore_callbacks.append(patch_diffusers_pipeline_call(model_or_pipe, engine, default_steps=default_steps))

    # 1. Hook root transformer.forward to advance denoising step & supply probe for adaptive schedulers
    orig_trans_forward = transformer.forward

    def _wrapped_trans_forward(*args: Any, **kwargs: Any) -> Any:
        timestep = kwargs.get("timestep")
        if timestep is None and len(args) >= 4:
            timestep = args[3]
        hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        pooled = kwargs.get("pooled_projections", args[2] if len(args) > 2 else None)

        # Build lightweight probe tensor (modulated input embedding if available, else hidden_states)
        probe = None
        if timestep is not None and pooled is not None and hasattr(transformer, "time_text_embed"):
            try:
                t_in = timestep.to(hidden_states.dtype) * 1000
                guidance = kwargs.get("guidance")
                if guidance is not None:
                    g_in = guidance.to(hidden_states.dtype) * 1000
                    probe = transformer.time_text_embed(t_in, g_in, pooled)
                else:
                    probe = transformer.time_text_embed(t_in, pooled)
            except Exception:
                probe = hidden_states
        else:
            probe = hidden_states

        engine.begin_step(timestep=extract_timestep_scalar(timestep), probe=probe)
        return orig_trans_forward(*args, **kwargs)

    transformer.forward = _wrapped_trans_forward
    restore_callbacks.append(lambda: setattr(transformer, "forward", orig_trans_forward))

    # 2. Patch FluxTransformerBlock (double-stream blocks)
    for idx, block in enumerate(transformer.transformer_blocks):
        orig_fwd = block.forward
        prefix = f"double.{idx}"

        def _make_double_fwd(blk: Any, pfx: str):
            def _double_forward(
                hidden_states: torch.Tensor,
                encoder_hidden_states: torch.Tensor,
                temb: torch.Tensor,
                image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                joint_attention_kwargs: Optional[Dict[str, Any]] = None,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                if engine.is_cache_step:
                    _, gate_msa, _, _, gate_mlp = blk.norm1(hidden_states, emb=temb)
                    _, c_gate_msa, _, _, c_gate_mlp = blk.norm1_context(encoder_hidden_states, emb=temb)

                    hidden_states = (
                        hidden_states
                        + gate_msa.unsqueeze(1) * engine.predict(f"{pfx}.img_attn")
                        + gate_mlp.unsqueeze(1) * engine.predict(f"{pfx}.img_mlp")
                    )
                    if getattr(blk, "_svd_has_ip_attn", False):
                        hidden_states = hidden_states + engine.predict(f"{pfx}.ip_attn")

                    encoder_hidden_states = (
                        encoder_hidden_states
                        + c_gate_msa.unsqueeze(1) * engine.predict(f"{pfx}.txt_attn")
                        + c_gate_mlp.unsqueeze(1) * engine.predict(f"{pfx}.txt_mlp")
                    )
                    if encoder_hidden_states.dtype == torch.float16:
                        encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
                    return encoder_hidden_states, hidden_states

                # Full computation step (matches diffusers FluxTransformerBlock.forward exactly)
                norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.norm1(
                    hidden_states, emb=temb
                )
                norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = (
                    blk.norm1_context(encoder_hidden_states, emb=temb)
                )
                joint_attention_kwargs = joint_attention_kwargs or {}
                attention_outputs = blk.attn(
                    hidden_states=norm_hidden_states,
                    encoder_hidden_states=norm_encoder_hidden_states,
                    image_rotary_emb=image_rotary_emb,
                    **joint_attention_kwargs,
                )

                if len(attention_outputs) == 2:
                    attn_output, context_attn_output = attention_outputs
                    ip_attn_output = None
                    blk._svd_has_ip_attn = False
                else:
                    attn_output, context_attn_output, ip_attn_output = attention_outputs
                    blk._svd_has_ip_attn = True

                engine.record(f"{pfx}.img_attn", attn_output)
                hidden_states = hidden_states + gate_msa.unsqueeze(1) * attn_output

                norm_hidden_states = blk.norm2(hidden_states)
                norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
                ff_output = blk.ff(norm_hidden_states)
                engine.record(f"{pfx}.img_mlp", ff_output)
                hidden_states = hidden_states + gate_mlp.unsqueeze(1) * ff_output

                if ip_attn_output is not None:
                    engine.record(f"{pfx}.ip_attn", ip_attn_output)
                    hidden_states = hidden_states + ip_attn_output

                engine.record(f"{pfx}.txt_attn", context_attn_output)
                encoder_hidden_states = encoder_hidden_states + c_gate_msa.unsqueeze(1) * context_attn_output

                norm_encoder_hidden_states = blk.norm2_context(encoder_hidden_states)
                norm_encoder_hidden_states = (
                    norm_encoder_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
                )
                context_ff_output = blk.ff_context(norm_encoder_hidden_states)
                engine.record(f"{pfx}.txt_mlp", context_ff_output)
                encoder_hidden_states = encoder_hidden_states + c_gate_mlp.unsqueeze(1) * context_ff_output

                if encoder_hidden_states.dtype == torch.float16:
                    encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
                return encoder_hidden_states, hidden_states

            return _double_forward

        block.forward = _make_double_fwd(block, prefix)
        restore_callbacks.append(lambda b=block, f=orig_fwd: setattr(b, "forward", f))

    # 3. Patch FluxSingleTransformerBlock (single-stream blocks)
    import inspect as _inspect

    for idx, block in enumerate(transformer.single_transformer_blocks):
        orig_fwd = block.forward
        key = f"single.{idx}.total"
        takes_enc = "encoder_hidden_states" in _inspect.signature(orig_fwd).parameters

        def _make_single_fwd(blk: Any, mod_key: str, has_enc: bool):
            if has_enc:
                def _single_forward(
                    hidden_states: torch.Tensor,
                    encoder_hidden_states: torch.Tensor,
                    temb: torch.Tensor,
                    image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
                ) -> Tuple[torch.Tensor, torch.Tensor]:
                    text_seq_len = encoder_hidden_states.shape[1]
                    hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
                    residual = hidden_states

                    if engine.is_cache_step:
                        _, gate = blk.norm(hidden_states, emb=temb)
                        proj_pred = engine.predict(mod_key)
                        hidden_states = residual + gate.unsqueeze(1) * proj_pred
                    else:
                        norm_hidden_states, gate = blk.norm(hidden_states, emb=temb)
                        mlp_hidden_states = blk.act_mlp(blk.proj_mlp(norm_hidden_states))
                        joint_attention_kwargs = joint_attention_kwargs or {}
                        attn_output = blk.attn(
                            hidden_states=norm_hidden_states,
                            image_rotary_emb=image_rotary_emb,
                            **joint_attention_kwargs,
                        )
                        proj_out = blk.proj_out(torch.cat([attn_output, mlp_hidden_states], dim=2))
                        engine.record(mod_key, proj_out)
                        hidden_states = residual + gate.unsqueeze(1) * proj_out

                    if hidden_states.dtype == torch.float16:
                        hidden_states = hidden_states.clip(-65504, 65504)

                    encoder_hidden_states, hidden_states = (
                        hidden_states[:, :text_seq_len],
                        hidden_states[:, text_seq_len:],
                    )
                    return encoder_hidden_states, hidden_states
                return _single_forward

            def _single_forward_legacy(
                hidden_states: torch.Tensor,
                temb: torch.Tensor,
                image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                joint_attention_kwargs: Optional[Dict[str, Any]] = None,
            ) -> torch.Tensor:
                residual = hidden_states
                if engine.is_cache_step:
                    _, gate = blk.norm(hidden_states, emb=temb)
                    proj_pred = engine.predict(mod_key)
                    hidden_states = residual + gate.unsqueeze(1) * proj_pred
                else:
                    norm_hidden_states, gate = blk.norm(hidden_states, emb=temb)
                    mlp_hidden_states = blk.act_mlp(blk.proj_mlp(norm_hidden_states))
                    joint_attention_kwargs = joint_attention_kwargs or {}
                    attn_output = blk.attn(
                        hidden_states=norm_hidden_states,
                        image_rotary_emb=image_rotary_emb,
                        **joint_attention_kwargs,
                    )
                    proj_out = blk.proj_out(torch.cat([attn_output, mlp_hidden_states], dim=2))
                    engine.record(mod_key, proj_out)
                    hidden_states = residual + gate.unsqueeze(1) * proj_out

                if hidden_states.dtype == torch.float16:
                    hidden_states = hidden_states.clip(-65504, 65504)
                return hidden_states
            return _single_forward_legacy

        block.forward = _make_single_fwd(block, key, takes_enc)
        restore_callbacks.append(lambda b=block, f=orig_fwd: setattr(b, "forward", f))

    return SVDCacheHandle(engine=engine, restore_callbacks=restore_callbacks, adapter_name="diffusers_flux")
