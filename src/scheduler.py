"""
Milestone 5 (v0.7.0): Configurable Shifted FlowMatch Sigma Schedule for Qwen-Image-2.1.

Implements resolution-aware dynamic exponential time-shifting matching
`FlowMatchEulerDiscreteScheduler` (`shift_terminal=None`) for configurable
20–50 step Base schedules as well as custom Turbo step counts.
"""

import math
from typing import List


def build_shifted_sigmas(
    num_steps: int,
    height: int = 1024,
    width: int = 1024,
    base_seq_len: int = 256,
    max_seq_len: int = 8192,
    base_shift: float = 0.5,
    max_shift: float = 0.9,
) -> List[float]:
    """
    Build a descending FlowMatch Euler sigma schedule with resolution-dependent
    exponential time shift (`mu` interpolated linearly by latent token count).
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")

    tokens = (height // 16) * (width // 16)
    mu = base_shift + (max_shift - base_shift) * (tokens - base_seq_len) / max(1, (max_seq_len - base_seq_len))
    exp_mu = math.exp(mu)

    sigmas: List[float] = []
    for i in range(num_steps):
        t = 1.0 - (i / num_steps)
        if i == 0 or t >= 1.0:
            s = 1.0
        else:
            s = exp_mu / (exp_mu + (1.0 / t - 1.0))
        sigmas.append(round(float(s), 6))
    return sigmas
