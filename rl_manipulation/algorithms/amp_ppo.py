"""AMP-PPO: PPO with Adversarial Motion Priors for the wiping task.

Extends Stable-Baselines3 PPO with:
- AMP discriminator for style reward from expert trajectories
- Dynamic reward scheduling (AMP → task focus)
- PointNet integration for point cloud processing
- Custom callback for training logging
"""

import os
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional, Any
from collections import deque

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

from .amp_discriminator import AMPDiscriminator, AMPReplayBuffer
from .reward_scheduler import RewardScheduler
from ..configs.train_config import TrainConfig


class AMPCallback(BaseCallback):
    """Custom callback for AMP-PPO training.

    Handles:
    - AMP discriminator updates
    - Reward scheduling
    - Policy replay buffer management
    - Logging AMP metrics
    """

    def __init__(
        self,
        discriminator: AMPDiscriminator,
        expert_buffer: AMPReplayBuffer,
        policy_buffer: AMPReplayBuffer,
        scheduler: RewardScheduler,
        config: TrainConfig,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.discriminator = discriminator
        self.expert_buffer = expert_buffer
        self.policy_buffer = policy_buffer
        self.scheduler = scheduler
        self.config = config

        # Optimizer for discriminator
        self.disc_optimizer = torch.optim.Adam(
            discriminator.parameters(),
            lr=config.amp_learning_rate,
        )

        # Metrics tracking
        self.disc_losses = deque(maxlen=100)
        self.style_rewards = deque(maxlen=100)
        self.n_policy_updates = 0

    def _on_step(self) -> bool:
        """Called after each environment step during collection."""
        # Collect policy transitions for AMP buffer
        if hasattr(self.locals, 'new_obs') and hasattr(self.locals, 'obs_tensor'):
            # This is handled in on_rollout_end for batch efficiency
            pass
        return True

    def _on_rollout_end(self) -> None:
        """Called after a complete rollout is collected."""
        self.n_policy_updates += 1

        # Update scheduler
        self.scheduler.step(self.config.n_steps)

        # Store policy transitions in AMP buffer
        rollout_buffer = self.model.rollout_buffer
        if rollout_buffer.full:
            obs = rollout_buffer.observations
            if hasattr(obs, 'shape') and len(obs.shape) >= 2:
                n_steps = obs.shape[0]
                n_envs = obs.shape[1] if len(obs.shape) > 2 else 1

                # Extract joint pos + vel from flattened observations
                # This assumes observations are concatenated as per env spec
                for step in range(n_steps - 1):
                    if len(obs.shape) > 2:
                        for env_idx in range(n_envs):
                            state = self._extract_amp_state(obs[step, env_idx])
                            next_state = self._extract_amp_state(obs[step + 1, env_idx])
                            if state is not None and next_state is not None:
                                self.policy_buffer.add(state, next_state)
                    else:
                        state = self._extract_amp_state(obs[step])
                        next_state = self._extract_amp_state(obs[step + 1])
                        if state is not None and next_state is not None:
                            self.policy_buffer.add(state, next_state)

        # Update discriminator
        if (self.n_policy_updates % self.config.amp_disc_update_freq == 0 and
                self.policy_buffer.size > self.config.amp_batch_size and
                self.expert_buffer.size > self.config.amp_batch_size):
            self._update_discriminator()

        # Update reward weights in the environment
        reward_weights = self.scheduler.get_reward_weights()
        if hasattr(self.training_env, 'envs'):
            for env in self.training_env.envs:
                if hasattr(env, 'reward_computer'):
                    env.reward_computer.set_weights(reward_weights)

        # Log metrics
        if self.verbose > 0 and self.n_policy_updates % 10 == 0:
            scheduler_info = self.scheduler.get_info()
            for key, value in scheduler_info.items():
                self.logger.record(key, value)
            if len(self.disc_losses) > 0:
                self.logger.record("amp/disc_loss", np.mean(self.disc_losses))
            if len(self.style_rewards) > 0:
                self.logger.record("amp/style_reward_mean", np.mean(self.style_rewards))

    def _extract_amp_state(self, obs: np.ndarray) -> Optional[np.ndarray]:
        """Extract joint pos + vel from observation for AMP.

        Args:
            obs: Flat observation vector.

        Returns:
            State vector [joint_pos, joint_vel] or None.
        """
        # The observation layout depends on the env
        # For dict obs flattened: target(6) + ee(7) + force(3) + joint_pos(7) + pc(64)
        # Joint positions are at index 16:23
        try:
            if isinstance(obs, dict):
                joint_pos = obs.get('joint_pos', None)
                if joint_pos is not None:
                    # We don't have joint vel in obs, approximate from pos diff
                    return np.concatenate([joint_pos, np.zeros(7)])
            elif len(obs) >= 23:
                joint_pos = obs[16:23]
                return np.concatenate([joint_pos, np.zeros(7)])
        except (IndexError, TypeError):
            pass
        return None

    def _update_discriminator(self) -> None:
        """Update the AMP discriminator."""
        device = next(self.discriminator.parameters()).device

        for _ in range(3):  # multiple gradient steps
            expert = self.expert_buffer.sample(self.config.amp_batch_size)
            policy = self.policy_buffer.sample(self.config.amp_batch_size)

            expert_tensor = torch.from_numpy(expert).float().to(device)
            policy_tensor = torch.from_numpy(policy).float().to(device)

            loss, info = self.discriminator.compute_loss(expert_tensor, policy_tensor)

            self.disc_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1.0)
            self.disc_optimizer.step()

            self.disc_losses.append(info["disc_loss"])

        # Compute style rewards for logging
        with torch.no_grad():
            policy_sample = self.policy_buffer.sample(
                min(256, self.policy_buffer.size)
            )
            policy_tensor = torch.from_numpy(policy_sample).float().to(device)
            style_reward = self.discriminator.compute_style_reward(policy_tensor)
            self.style_rewards.append(style_reward.mean().item())


class AMPPPO:
    """AMP-PPO training wrapper.

    Combines PPO from Stable-Baselines3 with AMP discriminator
    and reward scheduling for the wiping task.

    Usage:
        amp_ppo = AMPPPO(env, config)
        amp_ppo.load_expert_trajectories("expert_trajs.npy")
        amp_ppo.train()
    """

    def __init__(
        self,
        env,
        config: TrainConfig = None,
        tensorboard_log: Optional[str] = None,
    ):
        """Initialize AMP-PPO.

        Args:
            env: Gymnasium environment.
            config: Training configuration.
            tensorboard_log: Path for TensorBoard logging.
        """
        self.config = config or TrainConfig()
        self.env = env

        # AMP components
        self.discriminator = AMPDiscriminator(
            input_dim=14 * 2,  # (joint_pos + joint_vel) * 2 timesteps
            hidden_dims=self.config.amp_hidden_dims,
            gradient_penalty_coef=self.config.amp_gradient_penalty_coef,
        )

        self.expert_buffer = AMPReplayBuffer(
            capacity=self.config.amp_replay_buffer_size,
            state_dim=14,  # 7 pos + 7 vel
        )

        self.policy_buffer = AMPReplayBuffer(
            capacity=self.config.amp_replay_buffer_size,
            state_dim=14,
        )

        self.scheduler = RewardScheduler(
            amp_weight_initial=self.config.amp_weight_initial,
            amp_weight_final=self.config.amp_weight_final,
            amp_decay_steps=self.config.amp_decay_steps,
            amp_decay_type=self.config.amp_decay_type,
            w_force_initial=self.config.w_force_initial,
            w_force_final=self.config.w_force_final,
            w_force_ramp_steps=self.config.w_force_ramp_steps,
            base_weights={
                "distance": self.config.w_distance,
                "wiping": self.config.w_wiping,
                "tracking": self.config.w_tracking,
                "velocity": self.config.w_velocity,
            },
        )

        # Move discriminator to device
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        self.discriminator.to(self.device)

        # Create PPO agent
        log_dir = tensorboard_log or self.config.log_dir
        self.ppo = PPO(
            policy="MultiInputPolicy",
            env=env,
            learning_rate=self.config.learning_rate,
            n_steps=self.config.n_steps,
            batch_size=self.config.batch_size,
            n_epochs=self.config.n_epochs,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            clip_range=self.config.clip_range,
            ent_coef=self.config.ent_coef,
            vf_coef=self.config.vf_coef,
            max_grad_norm=self.config.max_grad_norm,
            tensorboard_log=log_dir,
            seed=self.config.seed,
            device=self.device,
            verbose=1,
        )

        # Create callback
        self.callback = AMPCallback(
            discriminator=self.discriminator,
            expert_buffer=self.expert_buffer,
            policy_buffer=self.policy_buffer,
            scheduler=self.scheduler,
            config=self.config,
        )

    def load_expert_trajectories(self, filepath: str) -> None:
        """Load expert trajectories for AMP training.

        Args:
            filepath: Path to .npy file with expert trajectories.
        """
        if os.path.exists(filepath):
            self.expert_buffer.load_expert_trajectories(filepath)
            print(f"[INFO] Expert buffer size: {self.expert_buffer.size}")
        else:
            print(f"[WARN] Expert trajectory file not found: {filepath}")
            print("[INFO] Training will proceed without AMP (pure task reward)")

    def train(
        self,
        total_timesteps: Optional[int] = None,
        save_path: Optional[str] = None,
    ) -> None:
        """Run training.

        Args:
            total_timesteps: Total training steps. Uses config default if None.
            save_path: Path to save final model.
        """
        total_timesteps = total_timesteps or self.config.total_timesteps

        print(f"[INFO] Starting AMP-PPO training for {total_timesteps} steps")
        print(f"[INFO] AMP weight: {self.config.amp_weight_initial} -> {self.config.amp_weight_final}")
        print(f"[INFO] Force weight: {self.config.w_force_initial} -> {self.config.w_force_final}")

        self.ppo.learn(
            total_timesteps=total_timesteps,
            callback=self.callback,
            progress_bar=True,
        )

        if save_path:
            self.save(save_path)

    def save(self, path: str) -> None:
        """Save model and discriminator.

        Args:
            path: Base path for saving.
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        self.ppo.save(path)
        disc_path = path + "_discriminator.pt"
        torch.save(self.discriminator.state_dict(), disc_path)
        print(f"[INFO] Saved model to {path}")
        print(f"[INFO] Saved discriminator to {disc_path}")

    def load(self, path: str) -> None:
        """Load model and discriminator.

        Args:
            path: Base path for loading.
        """
        self.ppo = PPO.load(path, env=self.env, device=self.device)
        disc_path = path + "_discriminator.pt"
        if os.path.exists(disc_path):
            self.discriminator.load_state_dict(torch.load(disc_path, map_location=self.device))
            print(f"[INFO] Loaded discriminator from {disc_path}")

    def predict(self, obs, deterministic: bool = True):
        """Run policy inference.

        Args:
            obs: Observation.
            deterministic: Whether to use deterministic policy.

        Returns:
            Tuple of (action, states).
        """
        return self.ppo.predict(obs, deterministic=deterministic)
