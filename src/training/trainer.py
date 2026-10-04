"""
Training loop — Proximal Policy Optimization (PPO).

PPO prevents destructive policy updates by clipping the surrogate objective.
This stops the oscillation pattern we saw with A2C where the policy would
converge, overshoot, collapse, and slowly recover.

Key features:
- Clipped surrogate objective (policy can't change too much per update)
- Multiple optimization epochs on each batch of collected data
- Stochastic policy sampling with entropy bonus
- Batched episode collection for stable gradients
"""

import math
import torch
import torch.nn.functional as F
from collections import defaultdict

from ..world_model import WorldModel
from ..neural_net import ActionNetwork
from ..environments.base import Environment


class Trainer:
    """Trains the dual architecture using PPO."""

    def __init__(
        self,
        world_model: WorldModel,
        action_net: ActionNetwork,
        env: Environment,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coeff: float = 0.5,
        entropy_coeff: float = 0.01,
        max_grad_norm: float = 0.5,
        batch_size: int = 5,
        ppo_epochs: int = 4,
    ):
        self.world_model = world_model
        self.action_net = action_net
        self.env = env
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coeff = value_coeff
        self.entropy_coeff = entropy_coeff
        self.max_grad_norm = max_grad_norm
        self.batch_size = batch_size
        self.ppo_epochs = ppo_epochs

        # Include action net params + any trainable world model params (encoder, attention)
        all_params = list(action_net.parameters())
        wm_params = list(world_model.parameters())
        if wm_params:
            all_params += wm_params
        self.optimizer = torch.optim.Adam(all_params, lr=lr)
        self.episode_count = 0
        self.history: dict[str, list] = defaultdict(list)

        self._reward_ema = 0.0
        self._ema_alpha = 0.05

    def get_epsilon(self) -> float:
        return 0.0

    def _collect_episode(self) -> dict:
        """Collect one episode trajectory."""
        obs = self.env.reset()
        self.world_model.reset_memory()

        states = []
        actions = []
        log_probs_old = []
        values = []
        rewards = []
        total_reward = 0.0

        done = False
        while not done:
            self.world_model.observe(obs)
            state_tensor = self.world_model.get_state_tensor()

            with torch.no_grad():
                logits, value = self.action_net(state_tensor)
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)

            states.append(state_tensor.clone())
            actions.append(action.item())
            log_probs_old.append(log_prob.item())
            values.append(value.item())

            obs, reward, done, info = self.env.step(action.item())
            rewards.append(reward)
            total_reward += reward

        return {
            "states": states,
            "actions": actions,
            "log_probs_old": log_probs_old,
            "values": values,
            "rewards": rewards,
            "total_reward": total_reward,
            "info": info,
        }

    def _compute_gae(self, rewards, values):
        """Compute GAE advantages and returns."""
        advantages = []
        returns = []
        gae = 0.0
        next_value = 0.0

        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * next_value - values[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])
            next_value = values[t]

        return advantages, returns

    def run_episode(self) -> dict:
        """Collect batch, run PPO update. Returns metrics."""
        # Collect batch of episodes
        all_states = []
        all_actions = []
        all_log_probs_old = []
        all_advantages = []
        all_returns = []
        batch_rewards = []
        batch_steps = []
        last_info = {}

        for _ in range(self.batch_size):
            ep = self._collect_episode()
            advantages, returns = self._compute_gae(ep["rewards"], ep["values"])

            all_states.extend(ep["states"])
            all_actions.extend(ep["actions"])
            all_log_probs_old.extend(ep["log_probs_old"])
            all_advantages.extend(advantages)
            all_returns.extend(returns)
            batch_rewards.append(ep["total_reward"])
            batch_steps.append(len(ep["rewards"]))
            last_info = ep["info"]

        # Convert to tensors
        states_t = torch.stack(all_states)
        actions_t = torch.tensor(all_actions, dtype=torch.long)
        old_log_probs_t = torch.tensor(all_log_probs_old)
        advantages_t = torch.tensor(all_advantages)
        returns_t = torch.tensor(all_returns)

        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # PPO update — multiple epochs on the same data
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        total_specialization_loss = 0
        specialization_coeff = 0.01

        for _ in range(self.ppo_epochs):
            logits, values = self.action_net(states_t)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            new_log_probs = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            # Clipped surrogate objective
            ratio = torch.exp(new_log_probs - old_log_probs_t)
            surr1 = ratio * advantages_t
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages_t
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = F.smooth_l1_loss(values, returns_t)

            # Concept specialization loss — encourage orthogonal concept slots
            spec_loss = self.world_model.concept_specialization_loss()

            loss = (
                policy_loss
                + self.value_coeff * value_loss
                - self.entropy_coeff * entropy
                + specialization_coeff * spec_loss
            )

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.action_net.parameters(), self.max_grad_norm)
            self.optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.item()
            total_specialization_loss += spec_loss.item()

        self.episode_count += self.batch_size

        avg_reward = sum(batch_rewards) / len(batch_rewards)
        self._reward_ema = self._ema_alpha * avg_reward + (1 - self._ema_alpha) * self._reward_ema

        wm_diag = self.world_model.get_diagnostics()
        metrics = {
            "episode": self.episode_count,
            "total_reward": avg_reward,
            "best_reward": max(batch_rewards),
            "reward_ema": self._reward_ema,
            "steps": sum(batch_steps) // self.batch_size,
            "epsilon": 0.0,
            "policy_loss": total_policy_loss / self.ppo_epochs,
            "value_loss": total_value_loss / self.ppo_epochs,
            "avg_value": sum(all_returns) / max(len(all_returns), 1),
            "entropy": total_entropy / self.ppo_epochs,
            "specialization_loss": total_specialization_loss / self.ppo_epochs,
            **wm_diag,
            **last_info,
        }

        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                self.history[k].append(v)

        return metrics

    def train(self, num_episodes: int, print_every: int = 10) -> None:
        """Train for ~N episodes, printing progress."""
        updates = num_episodes // self.batch_size
        for i in range(updates):
            metrics = self.run_episode()
            if (i + 1) % (print_every // self.batch_size or 1) == 0:
                print(
                    f"Episode {metrics['episode']:4d} | "
                    f"Reward: {metrics['total_reward']:7.1f} | "
                    f"Best: {metrics['best_reward']:7.1f} | "
                    f"EMA: {metrics['reward_ema']:7.1f} | "
                    f"Steps: {metrics['steps']:4d} | "
                    f"Value: {metrics['avg_value']:6.1f} | "
                    f"Entropy: {metrics['entropy']:.3f} | "
                    f"Concepts: {metrics['concept_norm_mean']:.3f}"
                )
