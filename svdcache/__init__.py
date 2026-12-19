"""SVD-Cache: Plug-and-Play Subspace-Aware Feature Caching for Diffusion Transformers (CVPR 2026)."""

from .adapters import (
    SVDCacheHandle,
    attach_diffusers_dit,
    attach_diffusers_flux,
    attach_diffusers_hunyuan,
    attach_generic,
    attach_svd_cache,
)
from .config import BandSpec, SVDCacheConfig, StepContext
from .engine import SVDCacheEngine
from .predictors import (
    AdamsBashforthPredictor,
    CallablePredictor,
    DeltaPredictor,
    DiscardPredictor,
    EMAPredictor,
    FoCaPredictor,
    HiCachePredictor,
    LagrangePredictor,
    Predictor,
    ReusePredictor,
    SpecaPredictor,
    TaylorPredictor,
    build_predictor,
    list_predictors,
    register_predictor,
)
from .schedulers import (
    CustomMaskScheduler,
    MagCacheScheduler,
    StepScheduler,
    TeaCacheScheduler,
    UniformScheduler,
    build_scheduler,
    list_schedulers,
    register_scheduler,
)
from .svd import BasisEntry, BasisStore, fast_right_svd, resolve_band_slices

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Config & Context
    "BandSpec",
    "SVDCacheConfig",
    "StepContext",
    # Core Engine & Basis
    "SVDCacheEngine",
    "BasisStore",
    "BasisEntry",
    "fast_right_svd",
    "resolve_band_slices",
    # Adapters
    "SVDCacheHandle",
    "attach_svd_cache",
    "attach_generic",
    "attach_diffusers_flux",
    "attach_diffusers_hunyuan",
    "attach_diffusers_dit",
    # Predictors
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
    # Schedulers
    "StepScheduler",
    "register_scheduler",
    "list_schedulers",
    "build_scheduler",
    "UniformScheduler",
    "CustomMaskScheduler",
    "TeaCacheScheduler",
    "MagCacheScheduler",
]
