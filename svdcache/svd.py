"""Fast exact Gram-matrix SVD and offline/online reference basis management."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from .config import BandSpec


_DTYPE_MAP = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


def resolve_dtype(name: Optional[str], fallback: torch.dtype) -> torch.dtype:
    if name is None:
        return fallback
    if isinstance(name, torch.dtype):
        return name
    key = name.lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{name}'. Choose from {sorted(_DTYPE_MAP)}.")
    return _DTYPE_MAP[key]


def fast_right_svd(
    feature: torch.Tensor,
    max_rank: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact singular values S and right singular vectors V^T via Gram eigendecomposition.

    Significantly faster than full ``torch.linalg.svd`` for tall token matrices (N >> D,
    e.g., FLUX 4096x3072 or HunyuanVideo 20400x3072) and safe inside ``torch.autocast``
    (always computes the Gram matrix and ``eigh`` in float32).

    Args:
        feature: Tensor of shape ``(..., D)``.
        max_rank: Optional cap on stored right singular vectors (all singular values ``S``
            are still returned so cumulative energy thresholds are exact).

    Returns:
        ``(S_full, Vt_k)`` where:
            - ``S_full`` has shape ``(min(N, D),)`` in float32, sorted descending.
            - ``Vt_k`` has shape ``(k, D)`` in float32 with orthonormal rows.
    """
    x_2d = feature.reshape(-1, feature.shape[-1])
    n_tokens, dim = x_2d.shape

    device_type = x_2d.device.type
    with torch.amp.autocast(device_type=device_type, enabled=False):
        x = x_2d.float()
        if n_tokens >= dim:
            gram = x.T @ x  # (D, D)
            evals, evecs = torch.linalg.eigh(gram)
            evals = evals.flip(0).clamp(min=0.0)
            v = evecs.flip(1)  # (D, D), columns are right singular vectors
            s_full = torch.sqrt(evals)
            k = min(max_rank, dim) if max_rank is not None else dim
            vt_k = v[:, :k].T.contiguous()  # (k, D)
        else:
            gram = x @ x.T  # (N, N)
            evals, evecs = torch.linalg.eigh(gram)
            evals = evals.flip(0).clamp(min=0.0)
            u = evecs.flip(1)  # (N, N)
            s_full = torch.sqrt(evals)
            k = min(max_rank, n_tokens) if max_rank is not None else n_tokens
            s_k = s_full[:k]
            u_k = u[:, :k]
            # V_k = X^T U_k diag(S_k)^{-1}, handling near-zero singular values cleanly
            valid = s_k > 1e-12
            v_k = torch.zeros((dim, k), device=x.device, dtype=torch.float32)
            if valid.any():
                v_k[:, valid] = (x.T @ u_k[:, valid]) / s_k[valid][None, :]
            # Orthonormalize columns via QR if any degenerate directions existed
            if not valid.all():
                v_k, _ = torch.linalg.qr(v_k, mode="reduced")
            vt_k = v_k.T.contiguous()  # (k, D)

    return s_full, vt_k


@dataclass
class BasisEntry:
    """Cached right-singular basis for a single DiT module."""

    s_full: torch.Tensor  # (R_full,) float32 on CPU or device
    vt: torch.Tensor      # (K_stored, D) orthonormal rows
    resolved_slices: Optional[List[Tuple[int, int]]] = None
    active_rank: int = 0

    @property
    def max_available_rank(self) -> int:
        return int(self.vt.shape[0])

    @property
    def feature_dim(self) -> int:
        return int(self.vt.shape[1])

    def memory_bytes(self) -> int:
        return (
            self.s_full.element_size() * self.s_full.nelement()
            + self.vt.element_size() * self.vt.nelement()
        )


def resolve_band_slices(
    s_full: torch.Tensor,
    max_available_rank: int,
    bands: List[BandSpec],
) -> Tuple[List[Tuple[int, int]], int]:
    """Resolve a list of ``BandSpec`` (rank or energy ranges) into concrete ``[start, end)`` slices.

    Returns:
        ``(slices, total_active_rank)`` where ``total_active_rank = max(end for _, end in slices)``.
    """
    if not bands:
        return [], 0

    s_sq = s_full.float().pow(2)
    total_energy = float(s_sq.sum().item())
    cum_energy = (
        torch.cumsum(s_sq, dim=0) / max(total_energy, 1e-12)
        if total_energy > 0.0
        else torch.linspace(0.0, 1.0, steps=s_full.shape[0], device=s_full.device)
    )

    slices: List[Tuple[int, int]] = []
    max_end = 0

    for band in bands:
        if band.rank is not None:
            start = min(band.rank[0], max_available_rank)
            end = min(band.rank[1], max_available_rank)
        else:
            assert band.energy is not None
            lo, hi = band.energy
            if lo <= 0.0:
                start = 0
            else:
                idx_lo = int(
                    torch.searchsorted(
                        cum_energy, torch.tensor(lo, device=cum_energy.device, dtype=cum_energy.dtype)
                    ).item()
                ) + 1
                start = min(idx_lo, max_available_rank)

            idx_hi = int(
                torch.searchsorted(
                    cum_energy, torch.tensor(hi, device=cum_energy.device, dtype=cum_energy.dtype)
                ).item()
            ) + 1
            end = max(start + 1, min(idx_hi, max_available_rank)) if start < max_available_rank else max_available_rank

        if end < start:
            end = start
        slices.append((start, end))
        if end > max_end:
            max_end = end

    return slices, max_end


class BasisStore:
    """Manages one-time offline or online SVD reference bases across all cached modules.

    Supports saving/loading lightweight ``.pt`` files so a basis computed once on a single
    reference prompt (e.g. ``"A red car."``) can be reused across prompts and runs.
    """

    def __init__(
        self,
        max_rank: int = 512,
        basis_dtype: str = "bfloat16",
    ) -> None:
        self.max_rank = max_rank
        self.basis_dtype = basis_dtype
        self._entries: Dict[str, BasisEntry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def keys(self):
        return self._entries.keys()

    def get(self, key: str) -> Optional[BasisEntry]:
        return self._entries.get(key)

    def fit_module(
        self,
        key: str,
        feature: torch.Tensor,
        bands: List[BandSpec],
        max_rank_override: Optional[int] = None,
    ) -> BasisEntry:
        """Compute and store the right-singular basis for ``key`` from a reference feature tensor."""
        cap = max_rank_override if max_rank_override is not None else self.max_rank
        # Ensure we keep at least as many vectors as any explicit rank band requests
        for b in bands:
            if b.rank is not None:
                cap = max(cap, b.rank[1])
        s_full, vt_k = fast_right_svd(feature, max_rank=cap)
        store_dtype = resolve_dtype(self.basis_dtype, feature.dtype)
        # Keep float32 if on CPU where bfloat16 matmul may be slower, else requested dtype
        if feature.device.type == "cpu" and store_dtype == torch.float16:
            store_dtype = torch.float32
        entry = BasisEntry(
            s_full=s_full.detach(),
            vt=vt_k.to(dtype=store_dtype).detach(),
        )
        slices, active_rank = resolve_band_slices(entry.s_full, entry.max_available_rank, bands)
        entry.resolved_slices = slices
        entry.active_rank = active_rank
        self._entries[key] = entry
        return entry

    def ensure_resolved(
        self,
        key: str,
        bands: List[BandSpec],
        device: torch.device,
    ) -> BasisEntry:
        """Ensure an existing basis entry is on ``device`` and has resolved band slices."""
        entry = self._entries[key]
        if entry.vt.device != device:
            target_dtype = resolve_dtype(self.basis_dtype, entry.vt.dtype)
            if device.type == "cpu" and target_dtype == torch.float16:
                target_dtype = torch.float32
            entry.vt = entry.vt.to(device=device, dtype=target_dtype)
            entry.s_full = entry.s_full.to(device=device, dtype=torch.float32)
        if entry.resolved_slices is None:
            slices, active_rank = resolve_band_slices(entry.s_full, entry.max_available_rank, bands)
            entry.resolved_slices = slices
            entry.active_rank = active_rank
        return entry

    def invalidate_resolved_slices(self) -> None:
        """Force band slice re-computation (e.g., when changing energy thresholds or bands)."""
        for entry in self._entries.values():
            entry.resolved_slices = None
            entry.active_rank = 0

    def memory_mb(self) -> float:
        total_bytes = sum(e.memory_bytes() for e in self._entries.values())
        return total_bytes / (1024.0 * 1024.0)

    def active_memory_mb(self) -> float:
        total_bytes = 0
        for e in self._entries.values():
            r = e.active_rank if e.active_rank > 0 else e.max_available_rank
            total_bytes += e.vt.element_size() * r * e.feature_dim
        return total_bytes / (1024.0 * 1024.0)

    def mean_active_rank(self) -> float:
        if not self._entries:
            return 0.0
        return sum(e.active_rank for e in self._entries.values()) / len(self._entries)

    def save(
        self,
        path: str,
        compact: bool = False,
        max_rank: Optional[int] = None,
        energy_cap: Optional[float] = None,
        min_rank: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save stored bases to a portable CPU ``.pt`` checkpoint.

        Args:
            path: Destination ``.pt`` file path.
            compact: If ``True``, trim each module's ``Vt`` to its currently resolved
                ``active_rank`` (smallest possible file for the active configuration).
            max_rank: Optional hard upper bound on saved rows of ``Vt`` per module.
            energy_cap: Optional cumulative energy cap in ``(0, 1]`` (e.g., ``0.90``);
                keeps enough singular vectors per module to cover ``energy_cap`` while
                still saving the full ``S_full`` spectrum.
            min_rank: Optional minimum number of singular vectors kept per module when
                ``compact`` or ``energy_cap`` is enabled (e.g., ``64`` for multi-band routing).
            metadata: Optional dictionary of descriptive metadata stored alongside the basis.
        """
        modules_payload: Dict[str, Dict[str, torch.Tensor]] = {}
        for key, entry in self._entries.items():
            s_cpu = entry.s_full.detach().float().cpu()
            vt_cpu = entry.vt.detach().cpu()
            keep = int(vt_cpu.shape[0])

            if energy_cap is not None:
                s_sq = s_cpu.pow(2)
                tot = float(s_sq.sum().item())
                if tot > 0.0:
                    cum = torch.cumsum(s_sq, dim=0) / tot
                    idx = int(torch.searchsorted(cum, torch.tensor(float(energy_cap))).item()) + 1
                    keep = min(keep, max(min_rank, idx))
            elif compact and entry.active_rank > 0:
                keep = min(keep, max(min_rank, int(entry.active_rank)))

            if max_rank is not None:
                keep = min(keep, int(max_rank))
            keep = max(1, min(keep, int(vt_cpu.shape[0])))

            modules_payload[key] = {
                "S_full": s_cpu.clone(),
                "Vt": vt_cpu[:keep, :].clone(),
            }

        payload: Dict[str, Any] = {
            "format": "svdcache_basis_v1",
            "modules": modules_payload,
        }
        if metadata:
            payload["metadata"] = dict(metadata)

        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path: str,
        basis_dtype: str = "bfloat16",
        max_rank: int = 512,
    ) -> "BasisStore":
        """Load a previously saved ``.pt`` basis file (compatible with legacy dicts too)."""
        raw = torch.load(path, map_location="cpu", weights_only=True)
        modules = raw["modules"] if isinstance(raw, dict) and "modules" in raw else raw
        store = cls(max_rank=max_rank, basis_dtype=basis_dtype)
        for key, item in modules.items():
            s_full = item.get("S_full", item.get("S")).float()
            vt = item["Vt"]
            if max_rank is not None and vt.shape[0] > max_rank:
                vt = vt[:max_rank, :].clone()
            store._entries[key] = BasisEntry(s_full=s_full, vt=vt)
        return store
