"""Configuration dataclasses and context structures for SVD-Cache."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union


PredictorSpec = Union[str, Any, Callable]
SchedulerSpec = Union[str, Any]


@dataclass
class BandSpec:
    """Specifies a singular-value subspace band and the predictor assigned to it.

    Users can partition the principal subspace either by explicit integer rank ranges
    (e.g., ``rank=(0, 32)``) or by cumulative singular-value energy ranges
    (e.g., ``energy=(0.0, 0.85)``). Exactly one of ``rank`` or ``energy`` must be set.

    Examples:
        >>> BandSpec(energy=(0.0, 0.85), predictor="foca")
        >>> BandSpec(rank=(0, 32), predictor="hicache", predictor_kwargs={"order": 2, "sigma": 1.0})
        >>> BandSpec(rank=(32, 96), predictor="ema", predictor_kwargs={"decay": 0.9})
    """

    predictor: PredictorSpec = "foca"
    predictor_kwargs: Dict[str, Any] = field(default_factory=dict)
    rank: Optional[Tuple[int, int]] = None
    energy: Optional[Tuple[float, float]] = None
    name: Optional[str] = None

    def __post_init__(self) -> None:
        if (self.rank is None) == (self.energy is None):
            raise ValueError(
                "BandSpec requires exactly one of `rank=(start, end)` or `energy=(low, high)`."
            )
        if self.rank is not None:
            s, e = self.rank
            if s < 0 or e <= s:
                raise ValueError(f"Invalid rank range {self.rank}; expected 0 <= start < end.")
        if self.energy is not None:
            lo, hi = self.energy
            if not (0.0 <= lo < hi <= 1.0):
                raise ValueError(
                    f"Invalid energy range {self.energy}; expected 0.0 <= low < high <= 1.0."
                )
        if self.name is None:
            if self.rank is not None:
                self.name = f"rank_{self.rank[0]}_{self.rank[1]}"
            else:
                self.name = f"energy_{self.energy[0]:.2f}_{self.energy[1]:.2f}"


@dataclass
class StepContext:
    """Runtime metadata passed to predictors and schedulers at each denoising step."""

    step: int = 0
    num_steps: int = 50
    step_type: str = "full"  # "full" or "cache"
    timestep: Optional[float] = None
    full_steps: List[int] = field(default_factory=list)
    module_key: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def last_full_step(self) -> int:
        return self.full_steps[-1] if self.full_steps else 0

    @property
    def prev_full_step(self) -> Optional[int]:
        return self.full_steps[-2] if len(self.full_steps) >= 2 else None

    @property
    def steps_since_full(self) -> int:
        return self.step - self.last_full_step

    @property
    def last_interval(self) -> int:
        if len(self.full_steps) >= 2:
            return max(1, self.full_steps[-1] - self.full_steps[-2])
        return 1


@dataclass
class SVDCacheConfig:
    """Top-level configuration for SVD-Cache.

    SVD-Cache decouples three orthogonal axes so researchers and practitioners can
    freely mix and match subspace partitions, per-band predictors, and step schedulers:

    1. **Subspace Decomposition (`bands` + `residual_predictor`)**:
       Choose energy-based or rank-based bands (or multiple heterogeneous bands) and assign
       any built-in or custom predictor to each band and to the orthogonal residual.
    2. **Basis Management (`one_time_svd`, `basis_path`, `max_basis_rank`)**:
       Compute SVD once on the first step (or load a precomputed offline reference basis)
       and reuse it across timesteps and prompts.
    3. **Step Scheduling (`scheduler`, `scheduler_kwargs`)**:
       Control which denoising steps execute full DiT computation vs. subspace-cached
       prediction (uniform interval, TeaCache adaptive, MagCache adaptive, or custom).
    """

    bands: List[BandSpec] = field(
        default_factory=lambda: [BandSpec(energy=(0.0, 0.85), predictor="foca")]
    )
    residual_predictor: PredictorSpec = "reuse"
    residual_predictor_kwargs: Dict[str, Any] = field(default_factory=dict)

    # Basis lifecycle
    one_time_svd: bool = True
    cross_prompt_basis: bool = True
    basis_path: Optional[str] = None
    max_basis_rank: int = 512
    basis_dtype: str = "bfloat16"  # "bfloat16", "float16", or "float32"
    state_dtype: Optional[str] = "bfloat16"  # dtype for cached low-rank coordinate history

    # Step schedule
    scheduler: SchedulerSpec = "uniform"
    scheduler_kwargs: Dict[str, Any] = field(
        default_factory=lambda: {"interval": 5, "first_enhance": 3}
    )

    # Optional per-module overrides: {module_key_or_regex: {"bands": ..., "residual_predictor": ...}}
    module_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Diagnostics / profiling
    profile: bool = False

    @classmethod
    def from_energy_threshold(
        cls,
        energy_threshold: float = 0.85,
        principal_predictor: PredictorSpec = "foca",
        principal_kwargs: Optional[Dict[str, Any]] = None,
        residual_predictor: PredictorSpec = "reuse",
        residual_kwargs: Optional[Dict[str, Any]] = None,
        interval: int = 5,
        first_enhance: int = 3,
        last_enhance: int = 0,
        scheduler: SchedulerSpec = "uniform",
        scheduler_kwargs: Optional[Dict[str, Any]] = None,
        basis_path: Optional[str] = None,
        **kwargs: Any,
    ) -> "SVDCacheConfig":
        """Convenience constructor matching Paper Algorithm 1 (single energy-threshold split)."""
        sched_kw = (
            dict(scheduler_kwargs)
            if scheduler_kwargs is not None
            else {"interval": interval, "first_enhance": first_enhance, "last_enhance": last_enhance}
        )
        return cls(
            bands=[
                BandSpec(
                    energy=(0.0, energy_threshold),
                    predictor=principal_predictor,
                    predictor_kwargs=dict(principal_kwargs or {}),
                    name="principal",
                )
            ],
            residual_predictor=residual_predictor,
            residual_predictor_kwargs=dict(residual_kwargs or {}),
            scheduler=scheduler,
            scheduler_kwargs=sched_kw,
            basis_path=basis_path,
            **kwargs,
        )

    @classmethod
    def from_rank_bands(
        cls,
        rank_bands: List[Tuple[int, int, PredictorSpec, Optional[Dict[str, Any]]]],
        residual_predictor: PredictorSpec = "reuse",
        residual_kwargs: Optional[Dict[str, Any]] = None,
        interval: int = 5,
        first_enhance: int = 3,
        scheduler: SchedulerSpec = "uniform",
        scheduler_kwargs: Optional[Dict[str, Any]] = None,
        basis_path: Optional[str] = None,
        **kwargs: Any,
    ) -> "SVDCacheConfig":
        """Convenience constructor for multi-band explicit rank partitioning.

        Example:
            >>> cfg = SVDCacheConfig.from_rank_bands([
            ...     (0, 32, "hicache", {"order": 2, "sigma": 1.0}),
            ...     (32, 64, "foca", None),
            ...     (64, 96, "ema", {"decay": 0.9}),
            ... ], residual_predictor="reuse", interval=5)
        """
        bands = [
            BandSpec(rank=(s, e), predictor=pred, predictor_kwargs=dict(pkw or {}))
            for (s, e, pred, pkw) in rank_bands
        ]
        sched_kw = (
            dict(scheduler_kwargs)
            if scheduler_kwargs is not None
            else {"interval": interval, "first_enhance": first_enhance}
        )
        return cls(
            bands=bands,
            residual_predictor=residual_predictor,
            residual_predictor_kwargs=dict(residual_kwargs or {}),
            scheduler=scheduler,
            scheduler_kwargs=sched_kw,
            basis_path=basis_path,
            **kwargs,
        )
