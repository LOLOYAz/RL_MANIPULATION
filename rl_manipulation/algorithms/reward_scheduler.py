"""Dynamic reward weight scheduler for AMP training.

Implements a schedule that:
- Starts with high AMP (style) reward weight for motion imitation
- Gradually decreases AMP weight over training
- Increases task reward weights, especially force control
"""

import numpy as np
from typing import Dict, Optional


class RewardScheduler:
    """Dynamic reward weight scheduler.

    Manages the transition from imitation-heavy training (high AMP weight)
    to task-focused training (high force control weight) over the course
    of training.

    Schedule:
    - Phase 1 (early): AMP weight high (0.7), force weight low (0.5)
    - Phase 2 (mid):   Gradual transition
    - Phase 3 (late):  AMP weight low (0.1), force weight high (5.0)

    Args:
        amp_weight_initial: Starting AMP reward weight.
        amp_weight_final: Final AMP reward weight.
        amp_decay_steps: Steps over which AMP weight decays.
        amp_decay_type: "linear" or "exponential".
        w_force_initial: Starting force reward weight.
        w_force_final: Final force reward weight.
        w_force_ramp_steps: Steps over which force weight ramps up.
        base_weights: Base task reward weights (constant terms).
    """

    def __init__(
        self,
        amp_weight_initial: float = 0.7,
        amp_weight_final: float = 0.1,
        amp_decay_steps: int = 3_000_000,
        amp_decay_type: str = "linear",
        w_force_initial: float = 0.5,
        w_force_final: float = 5.0,
        w_force_ramp_steps: int = 2_000_000,
        base_weights: Optional[Dict[str, float]] = None,
    ):
        self.amp_weight_initial = amp_weight_initial
        self.amp_weight_final = amp_weight_final
        self.amp_decay_steps = amp_decay_steps
        self.amp_decay_type = amp_decay_type

        self.w_force_initial = w_force_initial
        self.w_force_final = w_force_final
        self.w_force_ramp_steps = w_force_ramp_steps

        # Base weights for task rewards (these stay constant)
        self.base_weights = base_weights or {
            "distance": 1.0,
            "wiping": 2.0,
            "tracking": 0.5,
            "velocity": 0.1,
        }

        self._current_step = 0

    def step(self, n_steps: int = 1) -> None:
        """Advance the scheduler by n steps.

        Args:
            n_steps: Number of steps to advance.
        """
        self._current_step += n_steps

    def get_amp_weight(self) -> float:
        """Get current AMP reward weight.

        Returns:
            Current AMP weight.
        """
        progress = min(1.0, self._current_step / max(1, self.amp_decay_steps))

        if self.amp_decay_type == "linear":
            weight = self.amp_weight_initial + progress * (
                self.amp_weight_final - self.amp_weight_initial
            )
        elif self.amp_decay_type == "exponential":
            # Exponential decay: w_init * exp(-k * t)
            decay_rate = -np.log(self.amp_weight_final / max(self.amp_weight_initial, 1e-8))
            weight = self.amp_weight_initial * np.exp(-decay_rate * progress)
        else:
            weight = self.amp_weight_initial

        return float(np.clip(weight, self.amp_weight_final, self.amp_weight_initial))

    def get_task_weight(self) -> float:
        """Get current task reward weight (complement of AMP weight).

        Returns:
            Current task reward weight.
        """
        return 1.0 - self.get_amp_weight()

    def get_force_weight(self) -> float:
        """Get current force reward weight.

        Ramps up linearly from initial to final over ramp_steps.

        Returns:
            Current force weight.
        """
        progress = min(1.0, self._current_step / max(1, self.w_force_ramp_steps))
        weight = self.w_force_initial + progress * (
            self.w_force_final - self.w_force_initial
        )
        return float(weight)

    def get_reward_weights(self) -> Dict[str, float]:
        """Get all current reward weights.

        Returns:
            Dictionary of reward name -> weight.
        """
        weights = self.base_weights.copy()
        weights["force"] = self.get_force_weight()
        return weights

    def get_combined_weights(self) -> Dict[str, float]:
        """Get weights including AMP/task split.

        Returns:
            Dictionary with amp_weight, task_weight, and all reward weights.
        """
        return {
            "amp_weight": self.get_amp_weight(),
            "task_weight": self.get_task_weight(),
            **self.get_reward_weights(),
        }

    @property
    def current_step(self) -> int:
        """Current training step."""
        return self._current_step

    def get_info(self) -> Dict[str, float]:
        """Get scheduler state for logging.

        Returns:
            Dictionary of scheduler state info.
        """
        return {
            "scheduler/step": self._current_step,
            "scheduler/amp_weight": self.get_amp_weight(),
            "scheduler/task_weight": self.get_task_weight(),
            "scheduler/force_weight": self.get_force_weight(),
        }
