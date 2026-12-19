# SVD-Cache: Plug-and-Play Subspace-Aware Feature Caching for Diffusion Transformers

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/CVPR-2026-blue.svg" alt="CVPR 2026"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.9%2B-yellow.svg" alt="Python 3.9+"></a>
</p>

> **Official Plug-and-Play Implementation** of the CVPR 2026 paper:  
> ***Forecast the Principal, Stabilize the Residual: Subspace-Aware Feature Caching for Diffusion Transformers***  
> Guantao Chen*, Shikang Zheng*, Yuqi Lin, Linfeng Zhang

**SVD-Cache** is a clean, standalone, zero-fork PyTorch library that decouples **subspace decomposition** from **feature forecasting** and **step scheduling**. Instead of coupling caching logic to a forked model repository (such as TaylorSeer), `svdcache` exclusively owns:

1. **One-Time SVD Basis Management** — fast exact Gram-matrix SVD with lightweight portable `.pt` basis export & cross-prompt reuse.
2. **Arbitrary Subspace Partitioning** — split features by cumulative energy threshold (e.g., $\tau = 0.85$), multiple energy ranges, or explicit rank bands `[start, end)` plus the orthogonal residual.
3. **Pluggable Predictor & Scheduler Routing** — assign **any** built-in or user-defined predictor to each subspace band and residual, paired with **any** static or adaptive caching schedule.
4. **Exact Coordinate-Space Fast Path** — predicts directly in low-rank coordinates $C_t = F_t V_K \in \mathbb{R}^{N \times K}$ and reconstructs via $\hat{F} = F_t + (\hat{C} - C_t) V_K^T$ when reusing the residual, drastically reducing cache memory with zero approximation error.
5. **Non-Invasive Model Adapters** — attach in 2 lines to HuggingFace Diffusers (`FluxPipeline`, `HunyuanVideoPipeline`, `DiTPipeline`) or **any** PyTorch `nn.Module`, and call `.detach()` to restore the original model bit-identically.

---

## Architecture

```
                        Full Step t                            Cached Step t + Δ
                             │                                         │
                             ▼                                         ▼
                    Feature F_t (N × D)                       Skip Heavy DiT Block
                             │                                         │
              C_t = F_t V_K  ├───────────────────┐                     │
                             ▼                   ▼                     │
            ┌─────────────────────────────────┐  │     ┌───────────────┴───────────────┐
            │ User-Defined Subspace Bands     │  │     │ Per-Band Predictors           │
            │  • Band 1: [0, k1)   -> Pred 1  │  │     │  • Ĉ_1 = Pred_1.predict(ctx)  │
            │  • Band 2: [k1, k2)  -> Pred 2  │  │     │  • Ĉ_2 = Pred_2.predict(ctx)  │
            │  • ...                          │  │     │  • ...                        │
            └─────────────────────────────────┘  │     └───────────────┬───────────────┘
                                                 ▼                     ▼
                                      Residual R_t (Reuse / Custom)   F̂ = F_t + (Ĉ - C_t) V_K^T
                                                                      (Exact fast path when residual="reuse")
```

---

## Installation

```bash
git clone https://github.com/BlackMaple1203/SVDCache.git
cd SVDCache
pip install -e .

# Optional: HuggingFace Diffusers support
pip install -e ".[diffusers]"
```

---

## Quick Start

### 1. Plug-and-Play on Diffusers `FluxPipeline` (2 Lines)

```python
import torch
from diffusers import FluxPipeline
from svdcache import SVDCacheConfig, attach_svd_cache

pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16).to("cuda")

cfg = SVDCacheConfig.from_energy_threshold(
    energy_threshold=0.85,          # Adaptive rank per layer capturing 85% spectral energy
    principal_predictor="foca",     # Any built-in or custom predictor
    residual_predictor="reuse",     # Stabilize high-frequency orthogonal residual
    interval=5,
    first_enhance=3,
    basis_path="bases/flux1_dev_basis.pt",  # Ready-to-use bundled basis (or omit to fit online)
)

with attach_svd_cache(pipe, cfg) as handle:
    img1 = pipe("A red colored car.", num_inference_steps=50, guidance_scale=3.5).images[0]
    img2 = pipe("A golden retriever in a sunlit garden.", num_inference_steps=50).images[0]
    print(handle.stats())
# Exiting the context restores `pipe` byte-identically to the original model.
```

### 2. Multi-Band Heterogeneous Rank / Energy Routing

Assign completely different predictors to different singular-value bands (and even override specific layers by regex):

```python
from svdcache import BandSpec, SVDCacheConfig, attach_svd_cache

cfg = SVDCacheConfig(
    bands=[
        BandSpec(rank=(0, 16),  predictor="hicache", predictor_kwargs={"order": 2, "sigma": 1.5}),
        BandSpec(rank=(16, 40), predictor="foca"),
        BandSpec(rank=(40, 64), predictor="ema",     predictor_kwargs={"decay": 0.9, "mode": "cur_weighted"}),
    ],
    residual_predictor="reuse",
    # Optional per-module overrides (regex matched against module keys)
    module_overrides={
        r"\.img_mlp$": {
            "bands": [BandSpec(energy=(0.0, 0.85), predictor="ab", predictor_kwargs={"order": 2})],
            "residual_predictor": "reuse",
        }
    },
    scheduler="teacache",
    scheduler_kwargs={"rel_l1_thresh": 0.4, "first_enhance": 2, "last_enhance": 1},
    basis_path="bases/flux1_dev_basis.pt",
)

handle = attach_svd_cache(pipe, cfg)
```

### 3. Generic Adapter for Any Custom PyTorch `nn.Module`

Zero dependency on Diffusers — attach to any transformer/DiT by submodule name, regex, class, or predicate:

```python
from svdcache import SVDCacheConfig, attach_svd_cache

cfg = SVDCacheConfig.from_energy_threshold(energy_threshold=0.85, principal_predictor="hicache", interval=4)

with attach_svd_cache(my_model, cfg, target_modules=[r"\.attn$", r"\.mlp$"]) as handle:
    with torch.no_grad(), handle.generation(num_steps=20):
        for step in range(20):
            x = my_model(x, timestep=t[step])
```

---

## Built-in Predictor & Scheduler Zoo

SVD-Cache ships with **10 built-in subspace predictors** and **4 step schedulers** drawn from open-source DiT acceleration literature—all usable interchangeably on any band or residual:

### Predictors (`svdcache.list_predictors()`)

| Name | Method / Reference | Mathematical Formulation | Key Parameters |
|---|---|---|---|
| `reuse` | **FORA** (Selvaraju et al., 2024) | $\hat{x} = x_t$ | — |
| `discard` | Zero / Residual Ablation | $\hat{x} = 0$ | — |
| `ema` | **SVD-Cache** (CVPR 2026, Eq. 11) | Exponential moving average (`cur_weighted`, `recursive`, `extrap`) | `decay=0.9`, `mode="cur_weighted"` |
| `delta` | **Delta-DiT** (Chen et al., 2024) | Damped first-order velocity step $x_t + \alpha \Delta s \cdot v_t$ | `scale=0.5`, `max_delta_steps=None` |
| `taylor` | **TaylorSeer** (Liu et al., ICCV 2025) | $O$-th order finite-difference Taylor expansion | `order=2`, `damping=1.0` |
| `hicache` | **HiCache** (Feng et al., arXiv:2508.16984) | Scaled probabilists' Hermite polynomials $H_n(\Delta s; \sigma)$ | `order=2`, `sigma=1.5` |
| `lagrange` | Variable-Step Polynomial Extrapolation | Exact Lagrange polynomial through non-uniform full steps | `order=2`, `damping=1.0` |
| `foca` | **FoCa** (Zheng et al., arXiv:2508.16211) | ODE BDF-2 forecast + Heun calibration | `mode="stabilized"`, `max_ratio=1.0` |
| `ab` | **AB-Cache** (Yu et al., arXiv:2504.10540) | Variable-step Adams-Bashforth multistep ODE solver (AB-1/2/3) | `order=2`, `damping=0.5` |
| `speca` | **SpeCa**-style Damped Draft (ACM MM 2025) | Exponentially damped higher-order speculative Taylor forecast | `order=2`, `gamma=0.75` |

### Step Schedulers (`svdcache.list_schedulers()`)

| Name | Method / Reference | Behavior | Key Parameters |
|---|---|---|---|
| `uniform` | Static Interval (SVD-Cache / TaylorSeer / FORA) | Full steps during warmup/tail and every `interval` steps | `interval=5`, `first_enhance=3`, `last_enhance=0` |
| `custom` | User Mask / Predicate | Explicit list of full-step indices or custom callable | `full_steps=[...]`, `predicate=fn` |
| `teacache` | **TeaCache** (Liu et al., CVPR 2025) | Relative L1 probe drift + optional polynomial rescaling | `rel_l1_thresh=0.4`, `poly_coeffs=...` |
| `magcache` | **MagCache** (Ma et al., arXiv:2506.09045) | Cumulative L2 magnitude-ratio drift threshold | `mag_thresh=0.12`, `max_consecutive_cache=6` |

### Supported Adapters

| Adapter | Target Classes | Auto-Detected |
|---|---|---|
| `diffusers_flux` | `FluxPipeline`, `FluxTransformer2DModel` (Diffusers 0.31–0.35+) | Yes |
| `diffusers_hunyuan` | `HunyuanVideoPipeline`, `HunyuanVideoTransformer3DModel` | Yes |
| `diffusers_dit` | `DiTPipeline`, `DiTTransformer2DModel` | Yes |
| `generic` | Any PyTorch `nn.Module` via `target_modules` (names / regex / classes / predicate) | Via `target_modules` |

---

## Registering Your Own Predictor or Scheduler

### Option A: Decorator Registration

```python
import torch
from svdcache import Predictor, StepContext, register_predictor, SVDCacheConfig

@register_predictor("my_extrapolator")
class MyExtrapolator(Predictor):
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha

    def observe(self, x: torch.Tensor, state: dict, ctx: StepContext) -> None:
        if "last" in state:
            state["vel"] = (x - state["last"]) / float(ctx.last_interval)
        state["last"] = x.detach()

    def predict(self, state: dict, ctx: StepContext) -> torch.Tensor:
        if "vel" not in state:
            return state["last"]
        return state["last"] + self.alpha * ctx.steps_since_full * state["vel"]

cfg = SVDCacheConfig.from_energy_threshold(
    energy_threshold=0.85,
    principal_predictor="my_extrapolator",
    principal_kwargs={"alpha": 0.25},
)
```

### Option B: One-Line Inline Callable

Pass any function `fn(history, ctx) -> Tensor` directly (`history[0]` is the most recent full-step observation):

```python
cfg = SVDCacheConfig.from_energy_threshold(
    energy_threshold=0.85,
    principal_predictor=lambda hist, ctx: hist[0] if len(hist) < 2 else 1.1 * hist[0] - 0.1 * hist[1],
)
```

---

## Precomputed Offline SVD Bases (`bases/`)

Ready-to-use `.pt` bases are bundled in `bases/` (and auto-loaded by `scripts/*.sh`) so you can run immediately without fitting SVD online:

| File | Model | Modules | Size | Coverage |
|---|---|---:|---:|---|
| [`bases/flux1_dev_basis.pt`](bases/flux1_dev_basis.pt) | `FLUX.1-dev` (1024×1024) | 114 | 45.8 MB | $\tau \le 0.85$ + `min_rank=64` |
| [`bases/flux1_schnell_basis.pt`](bases/flux1_schnell_basis.pt) | `FLUX.1-schnell` (1024×1024) | 114 | 60.5 MB | $\tau \le 0.85$ |
| [`bases/hunyuan_video_basis.pt`](bases/hunyuan_video_basis.pt) | `HunyuanVideo` (t2v-720p) | 120 | 42.8 MB | $\tau \le 0.90$ + `min_rank=16` |
| [`bases/dit_xl_2_256_basis.pt`](bases/dit_xl_2_256_basis.pt) | `DiT-XL/2-256` (256×256) | 56 | 15.9 MB | $\tau \le 0.95$ + `min_rank=128` |

---

## Quick-Start Bash Scripts (`scripts/`)

All scripts auto-load the matching bundled basis in `bases/` (set `LOAD_BASIS=""` to fit online), accept environment-variable overrides (`PREDICTOR`, `INTERVAL`, `TAU`, `SCHEDULER`, `MODEL`), and forward extra CLI flags:

```bash
# 1. Zero-download quickstart (CPU/GPU): custom predictor + multi-band + 10-predictor toy benchmark
bash scripts/run_toy_demo.sh

# 2. FLUX.1-dev quickstart (auto-loads bases/flux1_dev_basis.pt)
PREDICTOR=foca INTERVAL=5 TAU=0.85 bash scripts/run_flux_quickstart.sh
SCHEDULER=teacache REL_L1_THRESH=0.4 bash scripts/run_flux_quickstart.sh

# 3. FLUX.1-dev multi-band heterogeneous routing (HiCache + FoCa + EMA + Reuse)
bash scripts/run_flux_multiband.sh

# 4. Fit your own offline SVD basis (.pt) once & reuse across prompts
bash scripts/run_flux_extract_and_reuse_basis.sh

# 5. Side-by-side comparison across multiple predictors sharing one SVD basis
PREDICTORS="foca ema hicache taylor ab reuse" bash scripts/run_flux_compare_predictors.sh

# 6. HunyuanVideo & DiT-XL/2 quickstart (auto-loads bundled bases)
PREDICTOR=foca INTERVAL=5 bash scripts/run_hunyuan_quickstart.sh
CLASS_LABEL=207 PREDICTOR=foca INTERVAL=4 bash scripts/run_dit_quickstart.sh
```

---

## Repository Structure

```
SVD-Cache/
├── svdcache/
│   ├── config.py           # BandSpec, SVDCacheConfig, StepContext
│   ├── svd.py              # Fast Gram-matrix SVD & BasisStore (fit/save/load)
│   ├── engine.py           # Model-agnostic subspace engine & coordinate-space fast path
│   ├── predictors/         # 10 built-in predictors + @register_predictor registry
│   ├── schedulers/         # 4 built-in schedulers (Uniform/Custom/TeaCache/MagCache)
│   └── adapters/           # Generic nn.Module + Diffusers (FLUX / HunyuanVideo / DiT)
├── bases/                  # Precomputed offline SVD basis checkpoints (.pt)
├── scripts/                # Quick-start bash launchers & runnable Python examples
│   ├── run_*.sh            # One-command launchers (FLUX / HunyuanVideo / DiT / toy demo)
│   └── examples/           # Runnable Diffusers, custom predictor, and toy benchmark scripts
├── pyproject.toml
├── README.md
└── LICENSE
```

---

## Citation

If you find SVD-Cache useful in your research or projects, please cite our paper:

```bibtex
@inproceedings{chen2026svdcache,
  title     = {Forecast the Principal, Stabilize the Residual: Subspace-Aware Feature Caching for Diffusion Transformers},
  author    = {Chen, Guantao and Zheng, Shikang and Lin, Yuqi and Zhang, Linfeng},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```
