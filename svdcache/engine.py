"""Core SVD-Cache subspace decomposition and prediction engine.

``SVDCacheEngine`` is completely model-agnostic: it knows nothing about FLUX,
HunyuanVideo, DiT, or Diffusers. It strictly owns:
    1. Right-singular basis fitting / loading / saving (``BasisStore``).
    2. Projection into user-specified rank or energy bands (``BandSpec``).
    3. Dispatching each band and the orthogonal residual to user-chosen predictors.
    4. Exact coordinate-space fast-path reconstruction (30-50x less cache memory).
    5. Step scheduling (``StepScheduler``) and runtime profiling.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from .config import BandSpec, SVDCacheConfig, StepContext
from .predictors import DiscardPredictor, Predictor, ReusePredictor, build_predictor
from .schedulers import StepScheduler, build_scheduler
from .svd import BasisStore, resolve_dtype


@dataclass
class _ModulePlan:
    bands: List[BandSpec]
    band_predictors: List[Predictor]
    residual_predictor: Predictor
    is_residual_reuse: bool
    is_residual_discard: bool


class SVDCacheEngine:
    """Model-agnostic subspace-aware feature caching engine."""

    def __init__(
        self,
        config: SVDCacheConfig,
        basis_store: Optional[BasisStore] = None,
    ) -> None:
        self.config = config
        if basis_store is not None:
            self.basis_store = basis_store
        elif config.basis_path is not None:
            self.basis_store = BasisStore.load(
                config.basis_path,
                basis_dtype=config.basis_dtype,
                max_rank=config.max_basis_rank,
            )
        else:
            self.basis_store = BasisStore(
                max_rank=config.max_basis_rank,
                basis_dtype=config.basis_dtype,
            )

        self.scheduler: StepScheduler = build_scheduler(
            config.scheduler, **config.scheduler_kwargs
        )
        self._module_plans: Dict[str, _ModulePlan] = {}
        self._module_states: Dict[str, Dict[str, Any]] = {}
        self._compiled_overrides: List[Tuple[re.Pattern, Dict[str, Any]]] = [
            (re.compile(pat), ov) for pat, ov in config.module_overrides.items()
        ]

        # Generation step state
        self._ctx = StepContext()
        self._step_types: List[str] = []
        self._in_generation: bool = False

        # Profiling counters (reset per generation)
        self._svd_fit_time: float = 0.0
        self._observe_time: float = 0.0
        self._predict_time: float = 0.0

    # ------------------------------------------------------------------
    # Generation & Step Lifecycle
    # ------------------------------------------------------------------

    @property
    def context(self) -> StepContext:
        return self._ctx

    @property
    def step_type(self) -> str:
        return self._ctx.step_type

    @property
    def is_cache_step(self) -> bool:
        return self._ctx.step_type == "cache"

    @property
    def is_full_step(self) -> bool:
        return self._ctx.step_type == "full"

    def begin_generation(self, num_steps: int) -> None:
        """Reset ephemeral per-generation states while preserving cross-prompt SVD bases."""
        self._module_states.clear()
        if not self.config.cross_prompt_basis:
            self.basis_store = BasisStore(
                max_rank=self.config.max_basis_rank,
                basis_dtype=self.config.basis_dtype,
            )
        self.scheduler.reset(num_steps)
        self._ctx = StepContext(step=-1, num_steps=num_steps, step_type="full", full_steps=[])
        self._step_types = []
        self._svd_fit_time = 0.0
        self._observe_time = 0.0
        self._predict_time = 0.0
        self._in_generation = True

    def end_generation(self) -> None:
        """Release ephemeral feature caches at the end of a generation (keeps SVD basis)."""
        self._module_states.clear()
        self._in_generation = False

    def begin_step(
        self,
        step: Optional[int] = None,
        num_steps: Optional[int] = None,
        timestep: Optional[float] = None,
        probe: Optional[torch.Tensor] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Advance to the next denoising step and query the scheduler for ``'full'`` vs ``'cache'``."""
        if not self._in_generation:
            self.begin_generation(num_steps if num_steps is not None else self._ctx.num_steps)

        next_step = (self._ctx.step + 1) if step is None else step
        total_steps = num_steps if num_steps is not None else self._ctx.num_steps
        decision = self.scheduler.decide(
            step=next_step,
            num_steps=total_steps,
            probe=probe,
            extra=extra,
        )
        if decision == "full":
            self._ctx.full_steps.append(next_step)

        self._ctx.step = next_step
        self._ctx.num_steps = total_steps
        self._ctx.step_type = decision
        self._ctx.timestep = timestep
        self._ctx.extra = dict(extra or {})
        self._step_types.append(decision)
        return decision

    # ------------------------------------------------------------------
    # Plan Resolution (supports per-module band & predictor overrides)
    # ------------------------------------------------------------------

    def _get_plan(self, key: str) -> _ModulePlan:
        plan = self._module_plans.get(key)
        if plan is not None:
            return plan

        bands = self.config.bands
        res_spec = self.config.residual_predictor
        res_kwargs = dict(self.config.residual_predictor_kwargs)

        for pat, ov in self._compiled_overrides:
            if pat.search(key):
                if "bands" in ov:
                    bands = ov["bands"]
                if "residual_predictor" in ov:
                    res_spec = ov["residual_predictor"]
                if "residual_predictor_kwargs" in ov:
                    res_kwargs = dict(ov["residual_predictor_kwargs"])
                break

        band_preds: List[Predictor] = []
        for b in bands:
            kw = dict(b.predictor_kwargs)
            if "state_dtype" not in kw and isinstance(b.predictor, str) and b.predictor.lower() != "discard":
                kw.setdefault("state_dtype", self.config.state_dtype)
            try:
                pred = build_predictor(b.predictor, **kw)
            except TypeError:
                # Custom predictor class or callable may not accept state_dtype
                kw.pop("state_dtype", None)
                pred = build_predictor(b.predictor, **kw)
            band_preds.append(pred)

        r_kw = dict(res_kwargs)
        if "state_dtype" not in r_kw and isinstance(res_spec, str) and res_spec.lower() != "discard":
            r_kw.setdefault("state_dtype", self.config.state_dtype)
        try:
            res_pred = build_predictor(res_spec, **r_kw)
        except TypeError:
            r_kw.pop("state_dtype", None)
            res_pred = build_predictor(res_spec, **r_kw)

        plan = _ModulePlan(
            bands=list(bands),
            band_predictors=band_preds,
            residual_predictor=res_pred,
            is_residual_reuse=isinstance(res_pred, ReusePredictor),
            is_residual_discard=isinstance(res_pred, DiscardPredictor),
        )
        self._module_plans[key] = plan
        return plan

    def _make_module_ctx(self, key: str) -> StepContext:
        return StepContext(
            step=self._ctx.step,
            num_steps=self._ctx.num_steps,
            step_type=self._ctx.step_type,
            timestep=self._ctx.timestep,
            full_steps=self._ctx.full_steps,
            module_key=key,
            extra=self._ctx.extra,
        )

    # ------------------------------------------------------------------
    # Core Subspace Operations: record (full step) & predict (cache step)
    # ------------------------------------------------------------------

    def record(self, key: str, feature: torch.Tensor) -> torch.Tensor:
        """Observe a freshly computed module output on a ``full`` step.

        Fits the one-time SVD basis on the first observation (unless preloaded), projects
        the feature into user-configured subspace bands, and updates each band's predictor
        and the residual predictor.

        Returns ``feature`` unchanged so callers can write ``out = engine.record(key, out)``.
        """
        t0 = time.perf_counter() if self.config.profile else 0.0
        plan = self._get_plan(key)
        ctx = self._make_module_ctx(key)
        orig_shape = feature.shape
        orig_dtype = feature.dtype
        device = feature.device

        mstate = self._module_states.setdefault(
            key,
            {
                "band_states": [{} for _ in plan.bands],
                "res_state": {},
            },
        )
        mstate["shape"] = orig_shape
        mstate["dtype"] = orig_dtype
        mstate["device"] = device

        # Special fast case: no principal bands -> pure full-space caching/prediction
        if not plan.bands:
            x_2d = feature.reshape(-1, orig_shape[-1]).detach()
            with torch.amp.autocast(device_type=device.type, enabled=False):
                plan.residual_predictor.observe(x_2d.float(), mstate["res_state"], ctx)
            if self.config.profile:
                self._observe_time += time.perf_counter() - t0
            return feature

        # Ensure SVD basis exists for this module
        if (not self.config.one_time_svd) or (key not in self.basis_store):
            t_svd = time.perf_counter()
            entry = self.basis_store.fit_module(key, feature, plan.bands)
            self._svd_fit_time += time.perf_counter() - t_svd
        else:
            entry = self.basis_store.ensure_resolved(key, plan.bands, device)

        k_active = entry.active_rank
        slices = entry.resolved_slices or []
        f_2d = feature.reshape(-1, orig_shape[-1]).detach()

        with torch.amp.autocast(device_type=device.type, enabled=False):
            f_f32 = f_2d.float()
            vt_k = entry.vt[:k_active, :].float()  # (K, D)
            # Project onto low-rank right-singular basis: C_t = F_t @ V_K (shape N x K)
            c_t = f_f32 @ vt_k.T

            # Dispatch each band's coordinates to its configured predictor
            for (start, end), pred, bstate in zip(slices, plan.band_predictors, mstate["band_states"]):
                if end > start:
                    pred.observe(c_t[:, start:end], bstate, ctx)

            # Residual handling:
            # - If residual is ReusePredictor: store ONLY (F_t, C_t) for exact coordinate-space fast path!
            # - If residual is DiscardPredictor: nothing to store!
            # - Otherwise: materialize R_t = F_t - C_t @ V_K^T and feed to residual predictor.
            if plan.is_residual_reuse:
                mstate["last_full_feat"] = f_2d
                st_dtype = resolve_dtype(self.config.state_dtype, orig_dtype)
                if device.type == "cpu" and st_dtype == torch.float16:
                    st_dtype = torch.float32
                mstate["last_full_coord"] = c_t.to(dtype=st_dtype)
            elif plan.is_residual_discard:
                pass
            else:
                r_t = f_f32 - (c_t @ vt_k)
                plan.residual_predictor.observe(r_t, mstate["res_state"], ctx)

        if self.config.profile:
            self._observe_time += time.perf_counter() - t0
        return feature

    def predict(self, key: str) -> torch.Tensor:
        """Predict the module output on a ``cache`` step by recombining subspace predictions."""
        t0 = time.perf_counter() if self.config.profile else 0.0
        mstate = self._module_states.get(key)
        if mstate is None:
            raise RuntimeError(
                f"SVDCacheEngine.predict('{key}') called before any full-step record('{key}'). "
                "Ensure step 0 is always scheduled as a 'full' step."
            )

        plan = self._get_plan(key)
        ctx = self._make_module_ctx(key)
        orig_shape = mstate["shape"]
        orig_dtype = mstate["dtype"]
        device = mstate["device"]

        # Pure full-space path when no SVD bands are configured
        if not plan.bands:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                out_2d = plan.residual_predictor.predict(mstate["res_state"], ctx)
            out = out_2d.to(dtype=orig_dtype).reshape(orig_shape)
            if self.config.profile:
                self._predict_time += time.perf_counter() - t0
            return out

        entry = self.basis_store.ensure_resolved(key, plan.bands, device)
        k_active = entry.active_rank
        slices = entry.resolved_slices or []

        with torch.amp.autocast(device_type=device.type, enabled=False):
            vt_k = entry.vt[:k_active, :].float()  # (K, D)

            if plan.is_residual_reuse:
                # Algebraically exact fast path:
                #   F_pred = C_hat @ V_K^T + (F_t - C_t @ V_K^T) = F_t + (C_hat - C_t) @ V_K^T
                c_t = mstate["last_full_coord"].float()
                c_hat = c_t.clone()
                for (start, end), pred, bstate in zip(slices, plan.band_predictors, mstate["band_states"]):
                    if end > start:
                        c_hat[:, start:end] = pred.predict(bstate, ctx)
                delta_c = c_hat - c_t
                f_pred_2d = mstate["last_full_feat"].float() + (delta_c @ vt_k)
            else:
                # Assemble predicted coordinates C_hat (N x K)
                n_tokens = 1
                for dim in orig_shape[:-1]:
                    n_tokens *= dim
                c_hat = torch.zeros((n_tokens, k_active), device=device, dtype=torch.float32)
                for (start, end), pred, bstate in zip(slices, plan.band_predictors, mstate["band_states"]):
                    if end > start:
                        c_hat[:, start:end] = pred.predict(bstate, ctx)
                f_low_2d = c_hat @ vt_k
                if plan.is_residual_discard:
                    f_pred_2d = f_low_2d
                else:
                    r_pred_2d = plan.residual_predictor.predict(mstate["res_state"], ctx)
                    f_pred_2d = f_low_2d + r_pred_2d

        out = f_pred_2d.to(dtype=orig_dtype).reshape(orig_shape)
        if self.config.profile:
            self._predict_time += time.perf_counter() - t0
        return out

    # ------------------------------------------------------------------
    # Basis Persistence & Diagnostics
    # ------------------------------------------------------------------

    def save_basis(
        self,
        path: str,
        compact: bool = False,
        max_rank: Optional[int] = None,
        energy_cap: Optional[float] = None,
        min_rank: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist the fitted offline SVD basis to disk for cross-session / cross-prompt reuse."""
        self.basis_store.save(
            path,
            compact=compact,
            max_rank=max_rank,
            energy_cap=energy_cap,
            min_rank=min_rank,
            metadata=metadata,
        )

    def load_basis(self, path: str) -> None:
        """Load a precomputed SVD basis from disk."""
        self.basis_store = BasisStore.load(
            path,
            basis_dtype=self.config.basis_dtype,
            max_rank=self.config.max_basis_rank,
        )

    def stats(self) -> Dict[str, Any]:
        """Return summary statistics for the most recent generation."""
        full_cnt = sum(1 for s in self._step_types if s == "full")
        cache_cnt = sum(1 for s in self._step_types if s == "cache")
        total = len(self._step_types)
        return {
            "total_steps": total,
            "full_steps": full_cnt,
            "cache_steps": cache_cnt,
            "theoretical_flops_speedup": (total / full_cnt) if full_cnt > 0 else 1.0,
            "step_types": list(self._step_types),
            "num_basis_modules": len(self.basis_store),
            "mean_active_rank": self.basis_store.mean_active_rank(),
            "basis_memory_mb": self.basis_store.memory_mb(),
            "active_basis_memory_mb": self.basis_store.active_memory_mb(),
            "svd_fit_time_sec": self._svd_fit_time,
            "observe_time_sec": self._observe_time,
            "predict_time_sec": self._predict_time,
            "total_cache_overhead_sec": self._svd_fit_time + self._observe_time + self._predict_time,
        }
