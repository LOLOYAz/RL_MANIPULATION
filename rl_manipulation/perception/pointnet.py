"""Lightweight PointNet encoder for wiping mark point cloud processing.

Architecture:
    Input: (N, 3) point cloud
    SharedMLP: 3 -> 64 -> 128 -> 256
    MaxPool over N points
    MLP: 256 -> 128 -> output_dim
    Output: (output_dim,) feature vector
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class PointNetEncoder(nn.Module):
    """Lightweight PointNet for encoding wiping mark point clouds.

    This network processes variable-size point clouds representing the
    remaining wiping marks on the target surface and produces a fixed-size
    feature vector for the RL policy.

    The architecture follows the original PointNet design but scaled down
    for efficiency:
    1. Shared MLPs process each point independently
    2. Max-pooling aggregates global features
    3. Final MLP produces the output feature vector

    Args:
        input_dim: Dimension of each point (default: 6 for xyz + nx,ny,nz).
        output_dim: Dimension of output feature vector (default: 64).
        hidden_dims: Tuple of hidden dimensions for shared MLP.
    """

    def __init__(
        self,
        input_dim: int = 6,
        output_dim: int = 64,
        hidden_dims: tuple = (64, 128, 256),
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        # Shared MLP (point-wise feature extraction)
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.ELU())
            in_dim = h_dim
        self.shared_mlp = nn.Sequential(*layers)

        # Global feature MLP (after max pooling)
        self.global_mlp = nn.Sequential(
            nn.Linear(hidden_dims[-1], 128),
            nn.LayerNorm(128),
            nn.ELU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, points: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass.

        Args:
            points: Point cloud tensor, shape (batch, N, input_dim) or (N, input_dim).
            mask: Optional boolean mask, shape (batch, N) or (N,).
                  True for valid points, False for padding.

        Returns:
            Feature vector, shape (batch, output_dim) or (output_dim,).
        """
        single = points.dim() == 2
        if single:
            points = points.unsqueeze(0)
            if mask is not None:
                mask = mask.unsqueeze(0)

        # Point-wise features: (batch, N, hidden_dims[-1])
        point_features = self.shared_mlp(points)

        # Apply mask before pooling
        if mask is not None:
            # Set masked points to -inf so they don't affect max pool
            point_features = point_features.masked_fill(
                ~mask.unsqueeze(-1), float('-inf')
            )

        # Max pooling over points: (batch, hidden_dims[-1])
        global_features, _ = point_features.max(dim=1)

        # Handle case where all points are masked
        global_features = torch.nan_to_num(global_features, nan=0.0, neginf=0.0)

        # Global MLP: (batch, output_dim)
        output = self.global_mlp(global_features)

        if single:
            output = output.squeeze(0)

        return output

    def encode(self, points: np.ndarray) -> np.ndarray:
        """Encode a numpy point cloud (convenience method for inference).

        Args:
            points: Point cloud, shape (N, 6) or (batch, N, 6).

        Returns:
            Feature vector as numpy array.
        """
        with torch.no_grad():
            device = next(self.parameters()).device
            pts_tensor = torch.from_numpy(points).float().to(device)
            features = self.forward(pts_tensor)
            return features.cpu().numpy()


class PointNetPolicy(nn.Module):
    """Policy network that integrates PointNet as a sub-module.

    Combines PointNet features with other observations for the actor-critic
    networks. This is designed to be used with SB3's custom policy interface.

    Args:
        obs_dim_no_pc: Total observation dim excluding point cloud features.
        pc_input_dim: Point dimension (6 for xyz + normals).
        pc_output_dim: PointNet output feature dimension.
        max_points: Maximum number of points in point cloud.
        hidden_dims: Hidden layer sizes for the main policy MLP.
    """

    def __init__(
        self,
        obs_dim_no_pc: int,
        pc_input_dim: int = 6,
        pc_output_dim: int = 64,
        max_points: int = 128,
        hidden_dims: tuple = (256, 128, 64),
    ):
        super().__init__()
        self.obs_dim_no_pc = obs_dim_no_pc
        self.pc_output_dim = pc_output_dim
        self.max_points = max_points

        # PointNet sub-module
        self.pointnet = PointNetEncoder(
            input_dim=pc_input_dim,
            output_dim=pc_output_dim,
        )

        # Combined feature processing
        total_input_dim = obs_dim_no_pc + pc_output_dim
        layers = []
        in_dim = total_input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ELU())
            in_dim = h_dim
        self.feature_net = nn.Sequential(*layers)
        self.feature_dim = hidden_dims[-1]

    def forward(
        self,
        other_obs: torch.Tensor,
        point_cloud: torch.Tensor,
        pc_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass combining all observation modalities.

        Args:
            other_obs: Non-PC observations, shape (batch, obs_dim_no_pc).
            point_cloud: Point cloud, shape (batch, max_points, 6).
            pc_mask: Point validity mask, shape (batch, max_points).

        Returns:
            Feature tensor, shape (batch, feature_dim).
        """
        # Extract point cloud features
        pc_features = self.pointnet(point_cloud, mask=pc_mask)

        # Concatenate all features
        combined = torch.cat([other_obs, pc_features], dim=-1)

        return self.feature_net(combined)
