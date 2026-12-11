"""Unit tests for src/teacache.py::sample_turbo_teacache."""

from typing import Callable, Optional

import pytest
import torch

import src.teacache as teacache_mod
from src.teacache import sample_turbo_teacache


class MockDiT:
    """Minimal CPU-friendly stand-in for QwenImage21DiTEngine."""

    def __init__(
        self,
        velocity_fn: Optional[Callable[[torch.Tensor, float], torch.Tensor]] = None,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
        num_layers: int = 2,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.num_layers = num_layers
        self.velocity_fn = velocity_fn
        self.forward_calls = 0

    def _txt_in(self, emb: torch.Tensor) -> torch.Tensor:
        return emb

    def forward_step(
        self,
        latents: torch.Tensor,
        emb: torch.Tensor,
        s,
        img_h: int,
        img_w: int,
        kv_cache=None,
        kv_cache_mode: Optional[str] = None,
        preprojected_txt: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        self.forward_calls += 1
        s_val = float(s.item()) if isinstance(s, torch.Tensor) else float(s)
        if self.velocity_fn is not None:
            return self.velocity_fn(latents, s_val)
        return torch.full_like(latents, fill_value=0.1 * s_val)


def _linear_velocity(latents: torch.Tensor, s: float) -> torch.Tensor:
    """Deterministic velocity strictly linear in sigma: v(s) = v0 + a * s."""
    v0 = torch.linspace(
        -0.5, 0.5, latents.numel(), device=latents.device, dtype=latents.dtype
    ).view_as(latents)
    a = torch.linspace(
        0.25, -0.25, latents.numel(), device=latents.device, dtype=latents.dtype
    ).view_as(latents)
    return v0 + a * s


def _const_modulated_input(dit, latents: torch.Tensor, sigma_val) -> torch.Tensor:
    return torch.ones((1, 4, 8), device=latents.device, dtype=latents.dtype)


def _dummy_emb(dit: MockDiT) -> torch.Tensor:
    return torch.zeros((1, 8, 16), device=dit.device, dtype=dit.dtype)


def _max_consecutive_run(indices: list[int]) -> int:
    if not indices:
        return 0
    ordered = sorted(indices)
    best = cur = 1
    for prev, nxt in zip(ordered, ordered[1:]):
        if nxt == prev + 1:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


def test_teacache_zero_thresh_runs_all_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(teacache_mod, "_compute_modulated_input", _const_modulated_input)
    dit = MockDiT()
    height, width = 128, 96

    latents, stats = sample_turbo_teacache(
        dit=dit,
        encoder_hidden_states=_dummy_emb(dit),
        height=height,
        width=width,
        seed=1001,
        teacache_thresh=0.0,
        warmup_steps=2,
        max_consec_skips=1,
    )

    assert stats["dit_passes"] == 8
    assert stats["skipped_steps"] == []
    assert dit.forward_calls == 8
    assert latents.shape == (1, 64, 1, height // 16, width // 16)


def test_teacache_warmup_and_final_step_never_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(teacache_mod, "_compute_modulated_input", _const_modulated_input)
    dit = MockDiT()

    _, stats = sample_turbo_teacache(
        dit=dit,
        encoder_hidden_states=_dummy_emb(dit),
        height=64,
        width=64,
        seed=1001,
        teacache_thresh=10.0,
        warmup_steps=2,
        max_consec_skips=1,
    )

    skipped = stats["skipped_steps"]
    assert 0 not in skipped
    assert 1 not in skipped
    assert 7 not in skipped
    assert len(skipped) > 0
    assert _max_consecutive_run(skipped) <= 1
    assert stats["dit_passes"] + len(skipped) == 8


def test_teacache_taylor_extrapolation_exact_for_linear_velocity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(teacache_mod, "_compute_modulated_input", _const_modulated_input)
    dit_full = MockDiT(velocity_fn=_linear_velocity)
    dit_cached = MockDiT(velocity_fn=_linear_velocity)
    emb = _dummy_emb(dit_full)

    latents_full, stats_full = sample_turbo_teacache(
        dit=dit_full,
        encoder_hidden_states=emb,
        height=64,
        width=64,
        seed=42,
        teacache_thresh=0.0,
        warmup_steps=2,
        max_consec_skips=2,
        taylor_damp=1.0,
    )
    latents_cached, stats_cached = sample_turbo_teacache(
        dit=dit_cached,
        encoder_hidden_states=emb,
        height=64,
        width=64,
        seed=42,
        teacache_thresh=10.0,
        warmup_steps=2,
        max_consec_skips=2,
        taylor_damp=1.0,
    )

    assert stats_full["dit_passes"] == 8
    assert len(stats_cached["skipped_steps"]) > 0
    assert stats_cached["dit_passes"] < 8
    max_diff = (latents_full - latents_cached).abs().max().item()
    assert max_diff < 1e-4


def test_teacache_dynamic_threshold_skips_small_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sigmas = [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125]
    # Small deltas on mid steps (2, 3), large deltas on late steps (4, 5, 6, 7).
    scale_by_sigma = {
        1.0: 1.0,
        0.875: 1.0,
        0.75: 1.005,
        0.625: 1.010,
        0.5: 2.0,
        0.375: 4.0,
        0.25: 8.0,
        0.125: 16.0,
    }

    def _dynamic_modulated_input(dit, latents: torch.Tensor, sigma_val) -> torch.Tensor:
        s_val = (
            float(sigma_val.item())
            if isinstance(sigma_val, torch.Tensor)
            else float(sigma_val)
        )
        scale = scale_by_sigma[round(s_val, 3)]
        return torch.full((1, 4, 8), scale, device=latents.device, dtype=latents.dtype)

    monkeypatch.setattr(
        teacache_mod, "_compute_modulated_input", _dynamic_modulated_input
    )
    dit = MockDiT()

    _, stats = sample_turbo_teacache(
        dit=dit,
        encoder_hidden_states=_dummy_emb(dit),
        height=64,
        width=64,
        seed=1001,
        sigmas=sigmas,
        teacache_thresh=0.15,
        warmup_steps=2,
        max_consec_skips=2,
    )

    assert stats["skipped_steps"] == [2, 3]
    assert stats["dit_passes"] == 6
    assert dit.forward_calls == 6
