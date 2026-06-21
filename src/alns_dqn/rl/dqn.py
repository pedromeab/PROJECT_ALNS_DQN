"""Training and evaluation routines for DQN-based operator selection.

Supports:
- pair policy (single-head over destroy/repair pairs)
- two-head policy (independent destroy and repair heads)
- uniform or stratified replay buffer
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ..config import (
    DQN_ENV_EPSILON_DECAY,
    DQN_ENV_EPSILON_FINAL,
    DQN_ENV_EPSILON_START,
    DQN_ENV_LOG_EVERY,
    DQN_ENV_MAX_STEPS_PER_EPISODE,
    DQN_POLICY_MODE,
    DQN_REPLAY_MIN_PER_STRATUM,
    DQN_REPLAY_STRATIFIED,
    DQN_SYNTH_EPSILON_DECAY,
    DQN_SYNTH_EPSILON_FINAL,
    DQN_SYNTH_EPSILON_START,
    DQN_TRAINER_BATCH_SIZE,
    DQN_TRAINER_BUFFER_CAPACITY,
    DQN_TRAINER_GAMMA,
    DQN_TRAINER_LR_PARAM,
    DQN_TRAINER_MAX_GRAD_NORM,
    DQN_TRAINER_OPTIMIZER_LR,
    DQN_TRAINER_TARGET_UPDATE_FREQ,
    DQN_TRAINER_TAU,
)
from .networks import QNetwork, TwoHeadQNetwork
from .replay import ReplayBuffer, StratifiedReplayBuffer


def _sanitize_state_array(state) -> np.ndarray:
    """Convert arbitrary state to finite ``float32`` numpy array."""
    arr = np.asarray(state, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)


def _top_margin(values_1d: torch.Tensor) -> float:
    """Return top1-top2 margin from a 1D tensor."""
    if values_1d.numel() <= 1:
        return float(torch.abs(values_1d[0]).item()) if values_1d.numel() == 1 else 0.0
    top2 = torch.topk(values_1d, k=2).values
    return float((top2[0] - top2[1]).item())


class DQNTrainer:
    """DQN trainer with optional two-head policy and stratified replay."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int | None = None,
        lr: float = DQN_TRAINER_LR_PARAM,
        gamma: float = DQN_TRAINER_GAMMA,
        buffer_capacity: int = DQN_TRAINER_BUFFER_CAPACITY,
        batch_size: int = DQN_TRAINER_BATCH_SIZE,
        target_update_freq: int = DQN_TRAINER_TARGET_UPDATE_FREQ,
        *,
        policy_mode: str = DQN_POLICY_MODE,
        num_destroy_ops: int | None = None,
        num_repair_ops: int | None = None,
        replay_stratified: bool = DQN_REPLAY_STRATIFIED,
        replay_min_per_stratum: int = DQN_REPLAY_MIN_PER_STRATUM,
    ):
        """Initialize networks, optimizer and replay memory."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = int(state_dim)
        self.policy_mode = str(policy_mode).strip().lower()
        if self.policy_mode not in {"pair", "two_head"}:
            raise ValueError(f"policy_mode invalido: {policy_mode}")

        self.action_dim = int(action_dim) if action_dim is not None else None
        self.num_destroy_ops = int(num_destroy_ops) if num_destroy_ops is not None else None
        self.num_repair_ops = int(num_repair_ops) if num_repair_ops is not None else None

        if self.policy_mode == "pair":
            if self.action_dim is None or self.action_dim <= 0:
                raise ValueError("action_dim deve ser informado para policy_mode='pair'.")
            self.q_network = QNetwork(self.state_dim, self.action_dim).to(self.device)
            self.target_network = QNetwork(self.state_dim, self.action_dim).to(self.device)
        else:
            if not self.num_destroy_ops or not self.num_repair_ops:
                raise ValueError("num_destroy_ops e num_repair_ops devem ser >0 para policy_mode='two_head'.")
            self.q_network = TwoHeadQNetwork(
                self.state_dim,
                self.num_destroy_ops,
                self.num_repair_ops,
            ).to(self.device)
            self.target_network = TwoHeadQNetwork(
                self.state_dim,
                self.num_destroy_ops,
                self.num_repair_ops,
            ).to(self.device)
            self.action_dim = int(self.num_destroy_ops * self.num_repair_ops)

        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=float(DQN_TRAINER_OPTIMIZER_LR))
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        if replay_stratified:
            self.replay_buffer = StratifiedReplayBuffer(
                capacity=int(buffer_capacity),
                min_per_stratum=int(replay_min_per_stratum),
            )
        else:
            self.replay_buffer = ReplayBuffer(int(buffer_capacity))
        self.target_update_freq = int(target_update_freq)
        self.train_steps = 0
        self.tau = float(DQN_TRAINER_TAU)
        self.max_grad_norm = float(DQN_TRAINER_MAX_GRAD_NORM)

    def is_action_space_compatible(self, other: "DQNTrainer") -> bool:
        """Return whether two trainers share compatible action space definition."""
        if self.policy_mode != other.policy_mode:
            return False
        if self.policy_mode == "pair":
            return int(self.action_dim) == int(other.action_dim)
        return (
            int(self.num_destroy_ops) == int(other.num_destroy_ops)
            and int(self.num_repair_ops) == int(other.num_repair_ops)
        )

    def _state_tensor(self, state) -> torch.Tensor:
        """Convert state to batched tensor on the trainer device."""
        state_clean = _sanitize_state_array(state)
        return torch.as_tensor(state_clean, dtype=torch.float32, device=self.device).unsqueeze(0)

    def select_action(self, state, epsilon: float, return_info: bool = False):
        """Select action using epsilon-greedy policy and optionally return confidence metadata."""
        explore = random.random() < float(epsilon)
        info: dict[str, Any] = {"mode": self.policy_mode, "epsilon": float(epsilon)}

        if self.policy_mode == "pair":
            if explore:
                action = random.randrange(int(self.action_dim))
                info.update(
                    {
                        "source": "explore",
                        "confidence": 0.0,
                    }
                )
                return (action, info) if return_info else action

            with torch.no_grad():
                q = self.q_network(self._state_tensor(state))[0]
                action = int(torch.argmax(q).item())
                conf = _top_margin(q)
                info.update(
                    {
                        "source": "exploit",
                        "confidence": float(conf),
                    }
                )
            return (action, info) if return_info else action

        # two_head
        if explore:
            action = (random.randrange(int(self.num_destroy_ops)), random.randrange(int(self.num_repair_ops)))
            info.update(
                {
                    "source": "explore",
                    "confidence": 0.0,
                    "confidence_destroy": 0.0,
                    "confidence_repair": 0.0,
                }
            )
            return (action, info) if return_info else action

        with torch.no_grad():
            q_destroy, q_repair = self.q_network(self._state_tensor(state))
            qd = q_destroy[0]
            qr = q_repair[0]
            d_idx = int(torch.argmax(qd).item())
            r_idx = int(torch.argmax(qr).item())
            conf_d = _top_margin(qd)
            conf_r = _top_margin(qr)
            conf = float(min(conf_d, conf_r))
            info.update(
                {
                    "source": "exploit",
                    "confidence": conf,
                    "confidence_destroy": float(conf_d),
                    "confidence_repair": float(conf_r),
                }
            )
            action = (d_idx, r_idx)
        return (action, info) if return_info else action

    def push_transition(self, state, action, reward, next_state, done, *, stratum: str | None = None):
        """Store one transition into replay buffer."""
        s = _sanitize_state_array(state)
        ns = _sanitize_state_array(next_state)
        r = float(reward) if np.isfinite(reward) else 0.0
        d = bool(done)
        if self.policy_mode == "two_head":
            if not (isinstance(action, tuple) and len(action) == 2):
                raise ValueError("Action deve ser tupla (destroy_idx, repair_idx) em two_head.")
            action_to_store = (int(action[0]), int(action[1]))
        else:
            action_to_store = int(action)
        self.replay_buffer.push(s, action_to_store, r, ns, d, stratum=stratum)

    def _update_pair(self, states, actions, rewards, next_states, dones) -> float | None:
        """Run one gradient update for pair policy."""
        states_np = np.nan_to_num(np.asarray(states, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
        next_np = np.nan_to_num(np.asarray(next_states, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
        rewards_np = np.nan_to_num(np.asarray(rewards, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        states_t = torch.as_tensor(states_np, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_t = torch.as_tensor(next_np, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_values = self.q_network(states_t).gather(1, actions_t)
        with torch.no_grad():
            next_actions = self.q_network(next_t).argmax(1, keepdim=True)
            next_q_values = self.target_network(next_t).gather(1, next_actions)
            target_q = rewards_t + self.gamma * next_q_values * (1.0 - dones_t)

        if not torch.isfinite(q_values).all() or not torch.isfinite(target_q).all():
            return None

        loss = nn.SmoothL1Loss()(q_values, target_q)
        if not torch.isfinite(loss):
            return None

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.soft_update()

        self.train_steps += 1
        return float(loss.item())

    def _update_two_head(self, states, actions, rewards, next_states, dones) -> float | None:
        """Run one gradient update for two-head policy."""
        states_np = np.nan_to_num(np.asarray(states, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
        next_np = np.nan_to_num(np.asarray(next_states, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
        rewards_np = np.nan_to_num(np.asarray(rewards, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        act_d = [int(a[0]) for a in actions]
        act_r = [int(a[1]) for a in actions]

        states_t = torch.as_tensor(states_np, dtype=torch.float32, device=self.device)
        act_d_t = torch.as_tensor(act_d, dtype=torch.long, device=self.device).unsqueeze(1)
        act_r_t = torch.as_tensor(act_r, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_t = torch.as_tensor(next_np, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        qd, qr = self.q_network(states_t)
        qd_sa = qd.gather(1, act_d_t)
        qr_sa = qr.gather(1, act_r_t)
        q_sa = 0.5 * (qd_sa + qr_sa)

        with torch.no_grad():
            next_qd_online, next_qr_online = self.q_network(next_t)
            next_d_idx = next_qd_online.argmax(1, keepdim=True)
            next_r_idx = next_qr_online.argmax(1, keepdim=True)

            next_qd_target, next_qr_target = self.target_network(next_t)
            next_qd = next_qd_target.gather(1, next_d_idx)
            next_qr = next_qr_target.gather(1, next_r_idx)
            next_q = 0.5 * (next_qd + next_qr)
            target_q = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        if not torch.isfinite(q_sa).all() or not torch.isfinite(target_q).all():
            return None

        loss = nn.SmoothL1Loss()(q_sa, target_q)
        if not torch.isfinite(loss):
            return None

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.soft_update()

        self.train_steps += 1
        return float(loss.item())

    def update(self):
        """Perform one optimization step if enough transitions are available."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        if self.policy_mode == "pair":
            return self._update_pair(states, actions, rewards, next_states, dones)
        return self._update_two_head(states, actions, rewards, next_states, dones)

    def _hybrid_reward_weights(
        self,
        progress_ratio: float,
        phase_split_1: float,
        phase_split_2: float,
        dense_weights: tuple[float, float, float],
        terminal_weights: tuple[float, float, float],
    ) -> tuple[float, float, str]:
        """Return dense/terminal reward weights according to training phase."""
        p = float(np.clip(progress_ratio, 0.0, 1.0))
        if p < phase_split_1:
            return float(dense_weights[0]), float(terminal_weights[0]), "A"
        if p < phase_split_2:
            return float(dense_weights[1]), float(terminal_weights[1]), "B"
        return float(dense_weights[2]), float(terminal_weights[2]), "C"

    def treinar_com_ambiente(
        self,
        env,
        num_episodios,
        max_steps_per_episode=DQN_ENV_MAX_STEPS_PER_EPISODE,
        epsilon_start=DQN_ENV_EPSILON_START,
        epsilon_final=DQN_ENV_EPSILON_FINAL,
        epsilon_decay=DQN_ENV_EPSILON_DECAY,
        log_csv: str | None = None,
        log_every: int = DQN_ENV_LOG_EVERY,
        *,
        global_episode_start: int = 0,
        total_global_episodes: int | None = None,
        reward_phase_split_1: float = 0.33,
        reward_phase_split_2: float = 0.66,
        reward_dense_weights: tuple[float, float, float] = (0.8, 0.5, 0.2),
        reward_terminal_weights: tuple[float, float, float] = (0.2, 0.5, 0.8),
        reward_terminal_clip: float = 1.0,
        on_episode_end: Callable[[dict[str, Any]], bool] | None = None,
    ):
        """Train DQN inside ALNS environment and return episode logs."""
        import pandas as pd

        if total_global_episodes is None:
            total_global_episodes = int(global_episode_start) + int(num_episodios)
        total_global_episodes = max(1, int(total_global_episodes))

        phase_split_1 = float(np.clip(reward_phase_split_1, 0.0, 1.0))
        phase_split_2 = float(np.clip(reward_phase_split_2, phase_split_1, 1.0))
        terminal_clip = max(1e-9, float(reward_terminal_clip))

        epsilon = float(epsilon_start)
        running_loss = 0.0
        loss_steps = 0
        self.q_network.train()
        stratum_key = str(getattr(env, "training_stratum", "global"))

        logs = []
        if log_csv is not None:
            Path(log_csv).parent.mkdir(parents=True, exist_ok=True)

        for ep in range(int(num_episodios)):
            global_episode = int(global_episode_start) + ep + 1
            progress_ratio = global_episode / total_global_episodes
            dense_w, terminal_w, reward_phase = self._hybrid_reward_weights(
                progress_ratio=progress_ratio,
                phase_split_1=phase_split_1,
                phase_split_2=phase_split_2,
                dense_weights=reward_dense_weights,
                terminal_weights=reward_terminal_weights,
            )

            env.set_modo_treino(True, fix_gamma=None, sem_SA=False)
            setattr(env, "training_episode_index", int(global_episode))
            env.reset_ep()

            state = _sanitize_state_array(env.extrair_estado())
            total_reward = 0.0
            custo_init = env.calculador_de_costos.calcular_custo_total(env.solucao_atual)
            best_ep_cost = custo_init
            final_step_cost = custo_init

            for step in range(int(max_steps_per_episode)):
                n = env.problema_vrp.num_clientes
                gmin, gmax = env.gamma_min, env.gamma_max
                perc = np.random.uniform(0.15, 0.40)
                env.gamma = max(gmin, min(gmax, int(perc * n)))

                action = self.select_action(state, epsilon, return_info=False)
                next_state, reward, new_cost, done = env.executar_passo(action)
                next_state = _sanitize_state_array(next_state)
                best_ep_cost = min(best_ep_cost, new_cost)
                final_step_cost = new_cost

                weighted_step_reward = dense_w * float(reward)
                self.push_transition(
                    state,
                    action,
                    weighted_step_reward,
                    next_state,
                    done,
                    stratum=stratum_key,
                )
                loss = self.update()
                if loss is not None and np.isfinite(loss):
                    running_loss += float(loss)
                    loss_steps += 1

                state = next_state
                total_reward += weighted_step_reward

                print(
                    f"[Ep {ep+1:03d}/{num_episodios}] Step {step+1}/{max_steps_per_episode} "
                    f"| gamma={env.gamma} | Action={action} | Reward={weighted_step_reward:.3f} | Cost={new_cost:.2f}"
                )
                if done:
                    break

            terminal_raw = (custo_init - best_ep_cost) / max(abs(custo_init), 1e-9)
            terminal_raw = float(np.clip(terminal_raw, -terminal_clip, terminal_clip))
            terminal_weighted = terminal_w * terminal_raw
            total_reward += terminal_weighted

            # terminal transition keeps the same action-shape used by policy mode
            terminal_action = 0 if self.policy_mode == "pair" else (0, 0)
            self.push_transition(
                state,
                terminal_action,
                terminal_weighted,
                state,
                True,
                stratum=stratum_key,
            )
            self.update()

            epsilon = max(float(epsilon_final), float(epsilon) * float(epsilon_decay))
            avg_loss = running_loss / max(1, loss_steps)
            if not np.isfinite(avg_loss):
                avg_loss = 0.0
            running_loss = 0.0
            loss_steps = 0

            logs.append(
                {
                    "episode": ep + 1,
                    "global_episode": global_episode,
                    "total_reward": float(total_reward),
                    "best_ep_cost": float(best_ep_cost),
                    "final_step_cost": float(final_step_cost),
                    "epsilon": float(epsilon),
                    "avg_loss": float(avg_loss),
                    "reward_phase": reward_phase,
                    "reward_dense_weight": float(dense_w),
                    "reward_terminal_weight": float(terminal_w),
                    "terminal_reward_raw": float(terminal_raw),
                    "terminal_reward_weighted": float(terminal_weighted),
                    "policy_mode": self.policy_mode,
                    "replay_stratum": stratum_key,
                }
            )

            if on_episode_end is not None:
                should_stop = bool(on_episode_end(dict(logs[-1])))
                if should_stop:
                    break

            if log_csv is not None and ((ep + 1) % int(log_every) == 0):
                pd.DataFrame(logs).to_csv(log_csv, index=False)

        env.set_modo_treino(False, fix_gamma=None, sem_SA=False)
        if log_csv is not None:
            pd.DataFrame(logs).to_csv(log_csv, index=False)
        return logs

    def treinar(
        self,
        num_episodios,
        epsilon_start=DQN_SYNTH_EPSILON_START,
        epsilon_final=DQN_SYNTH_EPSILON_FINAL,
        epsilon_decay=DQN_SYNTH_EPSILON_DECAY,
    ):
        """Synthetic training utility for debugging only."""
        epsilon = float(epsilon_start)
        for ep in range(int(num_episodios)):
            state = np.random.rand(self.state_dim)
            done = False
            total_reward = 0.0
            while not done:
                action = self.select_action(state, epsilon)
                next_state = np.random.rand(self.state_dim)
                reward = random.random()
                done = random.random() < 0.1
                self.push_transition(state, action, reward, next_state, done)
                self.update()
                state = next_state
                total_reward += float(reward)
            epsilon = max(float(epsilon_final), float(epsilon) * float(epsilon_decay))
            if (ep + 1) % 100 == 0:
                print(f"Episodio {ep+1} | Recompensa Total: {total_reward:.2f} | Epsilon: {epsilon:.2f}")

    def salvar_modelo(self, caminho):
        """Persist current model weights and metadata."""
        payload = {
            "state_dict": self.q_network.state_dict(),
            "policy_mode": self.policy_mode,
            "state_dim": int(self.state_dim),
            "action_dim": int(self.action_dim) if self.action_dim is not None else None,
            "num_destroy_ops": int(self.num_destroy_ops) if self.num_destroy_ops is not None else None,
            "num_repair_ops": int(self.num_repair_ops) if self.num_repair_ops is not None else None,
        }
        torch.save(payload, caminho)

    def carregar_modelo(self, caminho):
        """Load model weights from file (supports metadata or raw state_dict)."""
        payload = torch.load(caminho, map_location=self.device)
        if isinstance(payload, dict) and "state_dict" in payload:
            ckpt_mode = str(payload.get("policy_mode", "pair"))
            if ckpt_mode != self.policy_mode:
                raise RuntimeError(
                    f"Checkpoint policy_mode='{ckpt_mode}' incompativel com trainer policy_mode='{self.policy_mode}'."
                )
            state_dict = payload["state_dict"]
        else:
            state_dict = payload
        self.q_network.load_state_dict(state_dict)
        self.q_network.eval()
        self.target_network.load_state_dict(self.q_network.state_dict())

    def soft_update(self):
        """Soft-update target network parameters."""
        with torch.no_grad():
            for tp, p in zip(self.target_network.parameters(), self.q_network.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)


class DQNTester:
    """Simple synthetic tester kept for compatibility with current pipeline."""

    def __init__(self, dqn_trainer: DQNTrainer):
        """Initialize tester with a trained ``DQNTrainer``."""
        self.dqn_trainer = dqn_trainer

    def testar(self, num_episodios_teste: int):
        """Run synthetic episodes and report average reward."""
        self.dqn_trainer.q_network.eval()
        total_recompensas = []
        epsilon_teste = 0.0
        for ep in range(int(num_episodios_teste)):
            state = np.random.rand(self.dqn_trainer.state_dim)
            done = False
            recompensa_ep = 0.0
            while not done:
                action = self.dqn_trainer.select_action(state, epsilon_teste)
                _ = action
                next_state = np.random.rand(self.dqn_trainer.state_dim)
                reward = random.random()
                done = random.random() < 0.1
                state = next_state
                recompensa_ep += reward
            total_recompensas.append(recompensa_ep)
            print(f"Episodio de Teste {ep+1} | Recompensa Total: {recompensa_ep:.2f}")
        media_recompensa = sum(total_recompensas) / max(1, len(total_recompensas))
        print(f"\nRecompensa Media em Teste: {media_recompensa:.2f}")
        return media_recompensa


__all__ = ["DQNTrainer", "DQNTester"]
