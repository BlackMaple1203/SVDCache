# Precomputed Offline SVD Bases (`bases/`)

These ready-to-use `.pt` basis checkpoints allow immediate **zero-SVD-overhead** inference (`svd_fit_time = 0.00s`) across arbitrary prompts/classes without running SVD yourself.

| File | Target Model | Adapter | Modules | Size | Coverage (`bfloat16`) |
|---|---|---|---:|---:|---|
| `flux1_dev_basis.pt` | `black-forest-labs/FLUX.1-dev` (1024×1024) | `diffusers_flux` | 114 | 45.8 MB | All $\tau \le 0.85$ + `min_rank=64` (multi-band ready) |
| `flux1_schnell_basis.pt` | `black-forest-labs/FLUX.1-schnell` (1024×1024) | `diffusers_flux` | 114 | 60.5 MB | All $\tau \le 0.85$ |
| `hunyuan_video_basis.pt` | `hunyuanvideo-community/HunyuanVideo` (t2v-720p) | `diffusers_hunyuan` | 120 | 42.8 MB | All $\tau \le 0.90$ + `min_rank=16` |
| `dit_xl_2_256_basis.pt` | `facebook/DiT-XL-2-256` (256×256) | `diffusers_dit` | 56 | 15.9 MB | All $\tau \le 0.95$ + `min_rank=128` |

## Usage

Pass `basis_path="bases/<filename>.pt"` directly in `SVDCacheConfig` (or run any script in `scripts/`, which automatically loads the matching basis by default):

```python
from svdcache import SVDCacheConfig, attach_svd_cache

cfg = SVDCacheConfig.from_energy_threshold(
    energy_threshold=0.85,
    principal_predictor="foca",
    residual_predictor="reuse",
    interval=5,
    basis_path="bases/flux1_dev_basis.pt",
)
with attach_svd_cache(pipe, cfg) as handle:
    image = pipe("Any new prompt here.", num_inference_steps=50).images[0]
```

To export a compact basis for your own model or custom resolution:

```python
handle.save_basis("my_basis.pt", energy_cap=0.85, min_rank=64)  # or compact=True
```
