"""AMP (Adversarial Motion Priors) discriminator network.

The discriminator learns to distinguish between expert trajectories
(from OMPL planning) and policy-generated motions. Its output is
used as an additional style reward to guide the policy toward
natural, smooth motions.

Architecture: MLP with gradient penalty (WGAN-GP style).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class AMPDiscriminator(nn.Module):
    """AMP discriminator for adversarial motion prior training.

    The discriminator takes state-action pairs (specifically, consecutive
    joint positions and velocities from a trajectory) and classifies
    them as expert (real) or policy-generated (fake).

    The discriminator reward is:
        r_style = max(0, 1 - 0.25 * (D(s,a) - 1)^2)

    This provides a smooth reward signal that peaks when the
    discriminator cannot distinguish policy from expert motions.

    Args:
        input_dim: Dimension of the state-action input.
                   Typically 2 * (n_joints * 2) for (s_t, s_{t+1})
                   where s = [joint_pos, joint_vel].
        hidden_dims: Hidden layer sizes.
        gradient_penalty_coef: Weight for gradient penalty loss.
    """

    def __init__(
        self,
        input_dim: int = 56,  # 2 * (7 joints * 2 pos+vel) * 2 timesteps
        hidden_dims: tuple = (256, 128),
        gradient_penalty_coef: float = 10.0,
    ):
        super().__init__()
        self.gradient_penalty_coef = gradient_penalty_coef
        self.input_dim = input_dim

        # Build discriminator network
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ELU())
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input state-action pairs, shape (batch, input_dim).

        Returns:
            Discriminator scores, shape (batch, 1).
        """
        return self.net(x)

    def compute_style_reward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute AMP style reward from discriminator output.

        r_style = max(0, 1 - 0.25 * (D(x) - 1)^2)

        This reward is maximized when D(x) ≈ 1 (discriminator
        thinks the motion is expert-like).

        Args:
            x: Input state-action pairs, shape (batch, input_dim).

        Returns:
            Style rewards, shape (batch,).
        """
        with torch.no_grad():
            d_out = self.forward(x).squeeze(-1)
            reward = torch.clamp(1.0 - 0.25 * (d_out - 1.0) ** 2, min=0.0)
        return reward

    def compute_loss(
        self,
        expert_data: torch.Tensor,
        policy_data: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute discriminator loss with gradient penalty.

        Loss = E[D(policy)] - E[D(expert)] + λ * GP

        Args:
            expert_data: Expert state-action pairs, shape (batch, input_dim).
            policy_data: Policy state-action pairs, shape (batch, input_dim).

        Returns:
            Tuple of (total_loss, info_dict).
        """
        # Discriminator outputs
        d_expert = self.forward(expert_data)
        d_policy = self.forward(policy_data)

        # WGAN loss: maximize D(expert) - D(policy)
        # Equivalently minimize: D(policy) - D(expert)
        loss_expert = -d_expert.mean()
        loss_policy = d_policy.mean()

        # Gradient penalty
        gp = self._gradient_penalty(expert_data, policy_data)

        total_loss = loss_expert + loss_policy + self.gradient_penalty_coef * gp

        info = {
            "disc_loss": total_loss.item(),
            "disc_expert_mean": d_expert.mean().item(),
            "disc_policy_mean": d_policy.mean().item(),
            "gradient_penalty": gp.item(),
        }

        return total_loss, info

    def _gradient_penalty(
        self,
        expert_data: torch.Tensor,
        policy_data: torch.Tensor,
    ) -> torch.Tensor:
        """Compute gradient penalty (WGAN-GP).

        Enforces Lipschitz constraint by penalizing the gradient
        norm on interpolated samples.

        Args:
            expert_data: Expert samples.
            policy_data: Policy samples.

        Returns:
            Gradient penalty scalar.
        """
        batch_size = min(expert_data.size(0), policy_data.size(0))
        expert_data = expert_data[:batch_size]
        policy_data = policy_data[:batch_size]

        # Random interpolation
        alpha = torch.rand(batch_size, 1, device=expert_data.device)
        interpolated = alpha * expert_data + (1 - alpha) * policy_data
        interpolated.requires_grad_(True)

        # Discriminator output on interpolated
        d_interpolated = self.forward(interpolated)

        # Compute gradient
        gradients = torch.autograd.grad(
            outputs=d_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True,
            retain_graph=True,
        )[0]

        # Gradient penalty: (||∇D(x̂)||_2 - 1)^2
        gradient_norm = gradients.norm(2, dim=1)
        penalty = ((gradient_norm - 1.0) ** 2).mean()

        return penalty


class AMPReplayBuffer:
    """Replay buffer for storing expert and policy transitions for AMP.

    Stores state-transition pairs (s_t, s_{t+1}) from both expert
    demonstrations and policy rollouts.

    Args:
        capacity: Maximum buffer size.
        state_dim: Dimension of each state.
    """

    def __init__(self, capacity: int = 100_000, state_dim: int = 14):
        self.capacity = capacity
        self.state_dim = state_dim

        # Transition = (s_t, s_{t+1}) concatenated
        self.transition_dim = state_dim * 2
        self.buffer = np.zeros((capacity, self.transition_dim), dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add(self, state: np.ndarray, next_state: np.ndarray) -> None:
        """Add a transition to the buffer.

        Args:
            state: Current state, shape (state_dim,).
            next_state: Next state, shape (state_dim,).
        """
        transition = np.concatenate([state, next_state])
        self.buffer[self.ptr] = transition
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_batch(self, states: np.ndarray, next_states: np.ndarray) -> None:
        """Add a batch of transitions.

        Args:
            states: shape (batch, state_dim).
            next_states: shape (batch, state_dim).
        """
        transitions = np.concatenate([states, next_states], axis=1)
        batch_size = len(transitions)

        if self.ptr + batch_size <= self.capacity:
            self.buffer[self.ptr:self.ptr + batch_size] = transitions
        else:
            # Wrap around
            first = self.capacity - self.ptr
            self.buffer[self.ptr:] = transitions[:first]
            self.buffer[:batch_size - first] = transitions[first:]

        self.ptr = (self.ptr + batch_size) % self.capacity
        self.size = min(self.size + batch_size, self.capacity)

    def sample(self, batch_size: int) -> np.ndarray:
        """Sample a random batch of transitions.

        Args:
            batch_size: Number of transitions to sample.

        Returns:
            Transitions array, shape (batch_size, transition_dim).
        """
        indices = np.random.randint(0, self.size, size=batch_size)
        return self.buffer[indices].copy()

    def load_expert_trajectories(self, filepath: str, n_joints: int = 7) -> None:
        """Load expert trajectories and fill buffer with transitions.

        Args:
            filepath: Path to .npy file with expert trajectories.
            n_joints: Number of joints.
        """
        data_list = np.load(filepath, allow_pickle=True)

        for traj_data in data_list:
            # traj_data shape: (T, 1 + 2*n_joints) = [timestamp, pos, vel]
            positions = traj_data[:, 1:1+n_joints]
            velocities = traj_data[:, 1+n_joints:1+2*n_joints]

            # Create state as [pos, vel]
            states = np.concatenate([positions, velocities], axis=1)

            # Add consecutive state pairs
            for t in range(len(states) - 1):
                self.add(states[t], states[t + 1])

        print(f"[INFO] Loaded expert data: buffer size = {self.size}")
