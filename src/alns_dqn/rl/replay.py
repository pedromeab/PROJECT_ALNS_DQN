"""Replay buffers used by DQN training.

Includes:
- ``ReplayBuffer``: standard uniform sampling.
- ``StratifiedReplayBuffer``: balanced sampling across strata (e.g., families).
"""

from __future__ import annotations

import random
from collections import deque


class ReplayBuffer:
    """Standard uniform replay buffer."""

    def __init__(self, capacity: int):
        """Initialize bounded storage for transitions."""
        self.capacity = int(capacity)
        self.buffer = deque(maxlen=self.capacity)

    def push(self, state, action, reward, next_state, done, stratum: str | None = None):
        """Append one transition to the buffer."""
        _ = stratum  # keep signature compatible with stratified buffer
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """Sample a minibatch uniformly at random."""
        batch = random.sample(self.buffer, int(batch_size))
        states, actions, rewards, next_states, dones = zip(*batch)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        """Return number of stored transitions."""
        return len(self.buffer)


class StratifiedReplayBuffer:
    """Replay buffer with balanced sampling across named strata."""

    def __init__(self, capacity: int, min_per_stratum: int = 1):
        """Initialize per-stratum deques and insertion order."""
        self.capacity = int(capacity)
        self.min_per_stratum = max(1, int(min_per_stratum))
        self._buffers: dict[str, deque] = {}
        self._keys_cycle: list[str] = []
        self._rr_idx = 0
        self._total = 0

    def _ensure_stratum(self, key: str) -> None:
        """Create a new stratum container when needed."""
        if key in self._buffers:
            return
        self._buffers[key] = deque(maxlen=self.capacity)
        self._keys_cycle.append(key)

    def push(self, state, action, reward, next_state, done, stratum: str | None = None):
        """Append transition to the requested stratum."""
        key = str(stratum) if stratum is not None else "global"
        self._ensure_stratum(key)
        before = len(self._buffers[key])
        self._buffers[key].append((state, action, reward, next_state, done))
        after = len(self._buffers[key])
        if after > before:
            self._total += 1

    def _available_keys(self) -> list[str]:
        """Return strata with at least one transition."""
        return [k for k, v in self._buffers.items() if len(v) > 0]

    def sample(self, batch_size: int):
        """Sample a minibatch balancing draw counts across strata."""
        batch_size = int(batch_size)
        keys = self._available_keys()
        if not keys:
            raise ValueError("StratifiedReplayBuffer vazio; impossivel amostrar.")

        non_empty = [k for k in keys if len(self._buffers[k]) > 0]
        if not non_empty:
            raise ValueError("Nenhum estrato com transicoes.")

        per_key: dict[str, int] = {k: 0 for k in non_empty}
        base_take = max(self.min_per_stratum, batch_size // max(1, len(non_empty)))

        # First pass: reserve balanced quota (bounded by each stratum size).
        assigned = 0
        for k in non_empty:
            take = min(len(self._buffers[k]), base_take)
            per_key[k] = take
            assigned += take

        # Second pass: fill remaining slots round-robin on available strata.
        remaining = max(0, batch_size - assigned)
        rr = list(non_empty)
        rr_len = len(rr)
        ptr = self._rr_idx % rr_len
        while remaining > 0 and rr_len > 0:
            k = rr[ptr]
            if per_key[k] < len(self._buffers[k]):
                per_key[k] += 1
                remaining -= 1
            ptr = (ptr + 1) % rr_len
            if remaining <= 0:
                break
            if all(per_key[x] >= len(self._buffers[x]) for x in rr):
                break
        self._rr_idx = ptr

        # If still short (small total storage), fallback to random from merged pool.
        sampled = []
        for k, take in per_key.items():
            if take <= 0:
                continue
            sampled.extend(random.sample(list(self._buffers[k]), take))

        if len(sampled) < batch_size:
            merged = []
            for k in non_empty:
                merged.extend(list(self._buffers[k]))
            need = min(batch_size - len(sampled), len(merged))
            sampled.extend(random.sample(merged, need))

        if len(sampled) == 0:
            raise ValueError("Falha ao amostrar do StratifiedReplayBuffer.")

        # Ensure exact batch size when possible.
        if len(sampled) > batch_size:
            sampled = random.sample(sampled, batch_size)

        states, actions, rewards, next_states, dones = zip(*sampled)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        """Return total number of stored transitions across strata."""
        return int(sum(len(v) for v in self._buffers.values()))


__all__ = ["ReplayBuffer", "StratifiedReplayBuffer"]
