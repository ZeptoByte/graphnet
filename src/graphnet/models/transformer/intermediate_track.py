"""Intermediate track estimate and its per-sensor geometry.

The intermediate track is motivated by timing residuals and 
radial distances to a track for muon bundle rejection.

As an intermediate step in a model, a small head estimates a track (direction,
vertex position, vertex time) from a set of latent tokens. Every node
(sensor) has additional information appended to it: 
1. Its distance to the track's closest approach point (radial distance)
2. Timing Residual (First Hit Time against the expected arrival of
direct Cherenkov light from a muon infinite track prior). 

Any model with latent tokens `[B, M, D]` and flat nodes `[N, F]` (events
contiguous) can use it:

    track = IntermediateTrack(D, P, position_scale=500.0, time_scale=3e4)
    geometry, raw = track(x, latents, node_event)  # [N, P], [B, 7]
    h = h + geometry
"""

import math
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from pytorch_lightning import LightningModule
from torch import Tensor

from graphnet.models.components.attention_blocks import LatentAttentionPool
from graphnet.models.utils import track_geometry

C_LIGHT_VACUUM = 0.299792458  # speed of light in vacuum, metres per ns
# Muon speed in Ice

def cherenkov_delay(
    track_speed: float,
    phase_index: Optional[float],
    group_index: Optional[float],
) -> Tuple[float, Optional[float]]:
    """
    Compute `k`, and Cherenkov angle (degrees) of a track.

    From the emission point of unscattered photon to the dom,
    the delay time to the closest approach point is `k * r / v 
    'v = muon speed`, 
    `r` radial distance from the track to each DOM. 
    `k = (beta * n_group - cos(theta)) / sin(theta)` 
    Derived from the geometry of the Cherenkov light emission. 
    k is constant (fixed track speed/phase index).

    Args:
        track_speed: Speed of the muon in metres per ns.
        phase_index: Phase refractive index 
        group_index: Group refractive index (speed of light in the medium is `c / n_group`); 
            defaults to `phase_index`.

    Returns:
        `k` and the Cherenkov angle in degrees (`None` without an index).
    """
    if phase_index is None:
        if group_index is not None:
            raise ValueError("`group_index` needs `phase_index`.")
        return 0.0, None
    beta = track_speed / C_LIGHT_VACUUM
    n_group = phase_index if group_index is None else group_index
    if min(phase_index, n_group) <= 1.0:
        raise ValueError("Refractive indices must be above 1.")
    if beta > 1.0 + 1e-9:
        raise ValueError("`track_speed` cannot exceed c.")
    cos_c = 1.0 / (phase_index * beta) # Compute Cherenkov Angle
    if cos_c >= 1.0:
        raise ValueError("No Cherenkov light: need n * beta > 1.")
    sin_c = math.sqrt(1.0 - cos_c * cos_c)
    return (beta * n_group - cos_c) / sin_c, math.degrees(math.acos(cos_c))


def _per_axis(value: Union[float, Sequence[float]], name: str) -> List[float]:
    """A number or three numbers as a list of three floats."""
    if isinstance(value, (int, float)):
        return [float(value)] * 3
    values = [float(v) for v in value]
    if len(values) != 3:
        raise ValueError(f"`{name}` must be a number or three numbers.")
    return values


class IntermediateTrack(LightningModule):
    """Track estimate from latent tokens and its per-node geometry.

    (`LatentAttentionPool`) readout and predicts track trajectory,
    appending the timing resdiual and radial distance to each node.

    Input normalizations are undone in `geometry` for computation.
    Positions and times are converted to metres and ns with
    `position_scale` / `position_offset` and `time_scale` / `time_offset`,
    which must match how the inputs were normalised; the head predicts the
    vertex in the same normalised units.
    """

    def __init__(
        self,
        latent_dim: int,
        node_dim: int,
        hidden: int = 64,
        pool_heads: int = 4,
        position_columns: Sequence[int] = (0, 1, 2),
        time_column: int = 3,
        position_scale: Union[float, Sequence[float]] = 1.0,
        position_offset: Union[float, Sequence[float]] = 0.0,
        time_scale: float = 1.0,
        time_offset: float = 0.0,
        direction_points_to_source: bool = True,
        track_speed: float = C_LIGHT_VACUUM,
        phase_index: Optional[float] = None,
        group_index: Optional[float] = None,
        geo_length: float = 100.0,
        geo_time: float = 100.0,
        detach: bool = False,
    ) -> None:
        """Construct `IntermediateTrack`.

        Args:
            latent_dim: Width `D` of the latents the head reads.
            node_dim: Width `P` of the node representations (`geo_proj`).
            hidden: Hidden width of the head.
            pool_heads: Heads of the attention pool (must divide `D`).
            position_columns: Columns of `x` holding x, y, z.
            time_column: Column of `x` holding the hit time.
            position_scale: Metres per input position unit (one number or
                three): `metres = x * scale + offset`.
            position_offset: Metres offset of the input positions.
            time_scale: Nanoseconds per input time unit. (Input Scale)
            time_offset: Nanoseconds offset of the input times. (Input Shift)
            direction_points_to_source: If `True` (graphnet's convention),
                the predicted direction points back to the source, so the
                direction of travel is its negative.
            track_speed: Speed of the track in metres per ns.
            phase_index: Phase refractive index (Cherenkov angle); `None`:
                time of closest approach.
            group_index: Group refractive index (default `phase_index`).
            geo_length: Length scale in metres of the distance feature.
            geo_time: Time scale in ns of the timing-residual feature.
            detach: Stop gradients from the geometry features into the
                head, so that it is trained by its own losses only.
        """
        super().__init__()
        position_columns = [int(c) for c in position_columns]
        scale = _per_axis(position_scale, "position_scale")
        offset = _per_axis(position_offset, "position_offset")
        if hidden < 1:
            raise ValueError("`hidden` must be at least 1.")
        if len(position_columns) != 3:
            raise ValueError("`position_columns` needs x, y and z.")
        if min(scale) <= 0:
            raise ValueError("`position_scale` must be positive.")
        if min(time_scale, track_speed, geo_length, geo_time) <= 0:
            raise ValueError(
                "`time_scale`, `track_speed`, `geo_length` and `geo_time` "
                "must be positive."
            )
        self.delay_k, self.cherenkov_angle_deg = cherenkov_delay(
            track_speed, phase_index, group_index
        )
        self.position_columns = position_columns
        self.time_column = int(time_column)
        self.time_scale = float(time_scale)
        self.time_offset = float(time_offset)
        self.direction_points_to_source = bool(direction_points_to_source)
        self.track_speed = float(track_speed)
        self.geo_length = float(geo_length)
        self.geo_time = float(geo_time)
        self.detach = bool(detach)
        self.register_buffer(
            "position_scale", torch.tensor(scale), persistent=False
        )
        self.register_buffer(
            "position_offset", torch.tensor(offset), persistent=False
        )

        self.pool = LatentAttentionPool(latent_dim, pool_heads)
        self.head = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden, 7),
        )
        self.geo_proj = nn.Linear(2, node_dim)
        nn.init.zeros_(self.geo_proj.weight)
        nn.init.zeros_(self.geo_proj.bias)

    def estimate(self, latents: Tensor) -> Tensor:
        """Raw track estimate `[B, 7]` from latents `[B, M, D]`."""
        return self.head(self.pool(latents))

    def geometry(self, x: Tensor, raw: Tensor, node_event: Tensor) -> Tensor:
        """Per-node geometry features of the estimated track, `[N, 2]`.

        Args:
            x: Input node features, `[N, F]`.
            raw: Raw track estimate, `[B, 7]`.
            node_event: Event of every node, `[N]`.
        """
        track = (raw.detach() if self.detach else raw).float()
        travel = track[:, 0:3]
        if self.direction_points_to_source:
            travel = -travel
        scale, offset = self.position_scale, self.position_offset
        vertex = track[:, 3:6] * scale + offset  # metres
        t0 = track[:, 6] * self.time_scale + self.time_offset  # ns
        dom = x[:, self.position_columns].float() * scale + offset
        t_hit = x[:, self.time_column].float() * self.time_scale
        t_hit = t_hit + self.time_offset
        along, dist = track_geometry(
            dom, vertex[node_event], travel[node_event]
        )
        expected = t0[node_event] + (along + self.delay_k * dist) / (
            self.track_speed
        )
        feats = torch.stack(
            [
                torch.log1p(dist / self.geo_length),
                torch.asinh((t_hit - expected) / self.geo_time),
            ],
            dim=1,
        )
        return feats.to(x.dtype)

    def forward(  # type: ignore[override]
        self, x: Tensor, latents: Tensor, node_event: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Estimate the track and project its geometry to the nodes.

        Args:
            x: Input node features, `[N, F]`.
            latents: Latents the head reads, `[B, M, D]`.
            node_event: Event of every node, `[N]`.

        Returns:
            The projected geometry `[N, node_dim]` (to add to the nodes) and
            the raw track estimate `[B, 7]`.
        """
        raw = self.estimate(latents)
        return self.geo_proj(self.geometry(x, raw, node_event)), raw
