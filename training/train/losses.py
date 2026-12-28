"""Training losses (torch). The default ``ce`` is exactly the loss the shipped models used.

* ``ce``: cross-entropy with label smoothing (shipped p1 / r3).
* ``focal``: softmax focal loss on the label-smoothed target, ``-sum_c q_c (1 - p_c)^gamma log p_c``
  (Lin et al. 2017; calibration effect: Mukhoti et al. 2020). gamma = 0 equals ``ce``.
* ``unsafe_secure_penalty`` (restraint only): an extra term ``lambda * -log(1 - p_secure)`` on crops
  whose TRUE label is OPEN / PARTIAL. The term itself only pushes probability away from CLOSED / LOCKED on
  unsafe crops. A trained model can still get worse: see the task 5 results in docs/MODEL_CARD_restraint.md.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def smoothed_targets(y: torch.Tensor, k: int, smoothing: float) -> torch.Tensor:
    q = torch.full((len(y), k), smoothing / k, dtype=torch.float32, device=y.device)
    q.scatter_(1, y.view(-1, 1), 1.0 - smoothing + smoothing / k)
    return q


def focal_loss(logits: torch.Tensor, y: torch.Tensor, gamma: float, smoothing: float = 0.05) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=1)
    q = smoothed_targets(y, logits.shape[1], smoothing)
    return -(q * (1.0 - logp.exp()).pow(gamma) * logp).sum(1).mean()


def unsafe_secure_term(logits: torch.Tensor, y: torch.Tensor, unsafe: list[int], secure: list[int]) -> torch.Tensor:
    """Mean over the batch of ``-log(1 - p_secure)`` for truly unsafe crops (0 for the others)."""
    is_unsafe = torch.isin(y, torch.tensor(unsafe, device=y.device))
    if not bool(is_unsafe.any()):
        return logits.sum() * 0.0
    logp = F.log_softmax(logits, dim=1)
    # log(1 - p_secure) = log(sum of the non-secure probabilities), computed stably in log space
    other = [c for c in range(logits.shape[1]) if c not in secure]
    log_not_secure = torch.logsumexp(logp[:, other], dim=1)
    return -(log_not_secure * is_unsafe.float()).sum() / len(y)


def make_loss(kind: str = "ce", gamma: float = 2.0, smoothing: float = 0.05, unsafe_secure_penalty: float = 0.0,
              unsafe: list[int] | None = None, secure: list[int] | None = None):
    if kind not in ("ce", "focal"):
        raise ValueError(f"unknown loss {kind!r}")
    if not all(math.isfinite(v) and v >= 0 for v in (gamma, smoothing, unsafe_secure_penalty)):
        # NaN would switch the penalty off without a word; a negative penalty would reward false-secure
        raise ValueError("gamma, smoothing and unsafe_secure_penalty must be finite and >= 0")
    if unsafe_secure_penalty > 0 and (not unsafe or not secure):
        raise ValueError("unsafe_secure_penalty needs the unsafe and secure class lists")

    def loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        base = (F.cross_entropy(logits, y, label_smoothing=smoothing) if kind == "ce"
                else focal_loss(logits, y, gamma, smoothing))
        if unsafe_secure_penalty > 0:
            base = base + unsafe_secure_penalty * unsafe_secure_term(logits, y, unsafe, secure)
        return base

    return loss
