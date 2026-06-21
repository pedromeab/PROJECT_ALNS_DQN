"""Neural network architectures used by DQN policies.

Provides:
- ``QNetwork``: dueling single-head network for pair actions.
- ``TwoHeadQNetwork``: shared trunk with destroy/repair dueling heads.
"""

from __future__ import annotations

import torch.nn as nn

from ..config import QNETWORK_HIDDEN_DIM


class QNetwork(nn.Module):
    """Dueling single-head network for pair-based action spaces."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = QNETWORK_HIDDEN_DIM):
        """Initialize shared trunk and dueling heads."""
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.adv = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.val = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        """Return Q-values for all pair actions."""
        f = self.feature(x)
        a = self.adv(f)
        v = self.val(f)
        return v + a - a.mean(dim=1, keepdim=True)


class TwoHeadQNetwork(nn.Module):
    """Dueling two-head network for independent destroy/repair decisions."""

    def __init__(
        self,
        state_dim: int,
        num_destroy_ops: int,
        num_repair_ops: int,
        hidden_dim: int = QNETWORK_HIDDEN_DIM,
    ):
        """Initialize shared trunk and separated destroy/repair dueling heads."""
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.adv_destroy = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_destroy_ops),
        )
        self.val_destroy = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.adv_repair = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_repair_ops),
        )
        self.val_repair = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        """Return tuple ``(q_destroy, q_repair)`` for all actions in each head."""
        f = self.feature(x)

        ad = self.adv_destroy(f)
        vd = self.val_destroy(f)
        q_destroy = vd + ad - ad.mean(dim=1, keepdim=True)

        ar = self.adv_repair(f)
        vr = self.val_repair(f)
        q_repair = vr + ar - ar.mean(dim=1, keepdim=True)

        return q_destroy, q_repair


__all__ = ["QNetwork", "TwoHeadQNetwork"]
