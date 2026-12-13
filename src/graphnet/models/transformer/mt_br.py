"""
Multitask latent transformer for bundle rejection.
"""

import os
from typing import (
    List,
    Optional,
    Set,
    Tuple,
    Union,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data

from graphnet.models.components.embedding import SensorEmbedding
from graphnet.models.components.attention_blocks import (
    MLP_TYPES,
    Block,
    LatentAnchorBias,
    LatentCrossAttention,
)
from graphnet.models.gnn.gnn import GNN
from graphnet.models.transformer.node_plan import (
    FusedWriteBack,
    NeighbourPlanner,
    PaddedLayout,
    SparseNodeAttention,
)
from graphnet.models.transformer.training_helper import TrainingScheduler
from graphnet.models.transformer.latent_readout import LatentReadout
from graphnet.models.transformer.intermediate_track import (
    IntermediateTrack,
    cherenkov_delay,
)

SPEED_OF_LIGHT = 0.299792458  # speed of light in vacuum, metres per ns


def _per_axis(value: Union[float, List[float]], name: str) -> List[float]:
    """A number or three numbers as a list of three floats."""
    if isinstance(value, (int, float)):
        return [float(value)] * 3
    values = [float(v) for v in value]
    if len(values) != 3:
        raise ValueError(f"`{name}` must be a number or three numbers.")
    return values


class MultiTaskBundleRejection(TrainingScheduler, GNN):
    """Multitask latent transformer with sparse node attention.

    Perceiver-Style (arXiv:2103.03206) latent transformer with local attention among 
    the nodes and attention between the nodes and the latents. 

    The training scheduler schedules the auxiliary tasks and the intermediate
    track trajectory, as well as the cross-task attention between the tasks. 
    More details are in the TrainingScheduler module docstring.

    Node features can be emidded using a fixed Fourier ladder of sinusoidal 
    wavelengths, with a small MLP to map them to the pulse width. Additional
    details in the SensorEmbedding module docstring.
    
    This narrow pulse stream (`pulse_dim`) is refined by local attention, read
    by `n_tasks * n_latents` latent tokens (width `hidden_dim`), refined by
    latent self-attention, written back to the pulses and read again. Each
    task reads its latents out into its own `out_dim`-dimensional vector. 

    In addition to the task latents, there are shared and auxiliary latents. 
    The shared latents are owned by no task and read by every task head. The auxiliary
    latents are eventaully connected to the main tasks. Optionally, the task heads can
    even read all latents, with a cross-task gate that fades in between epochs `cross_task_start`
    adn `cross_task_start + cross_task_epochs`.
    """

    def __init__(
        self,
        n_features: int,
        dropout: float = 0.1,
        hidden_dim: int = 128,
        num_heads: int = 4,
        pulse_dim: int = 128,
        cross_heads: int = 4,
        kv_heads: int = 2,
        n_latents: int = 4,
        latent_blocks: int = 1,
        mlp_ratio: int = 2,
        mlp_type: str = "gelu",
        qk_norm: bool = False,
        drop_path: float = 0.0,
        n_wavelengths: int = 8,
        wavelength_range: Tuple[float, float] = (5.0, 1000.0),
        speed_of_light: float = 0.299792458,
        position_columns: Optional[List[int]] = None,
        time_column: int = 3,
        readout: str = "attention",
        out_dim: Optional[int] = 96,
        n_tasks: int = 1,
        spacetime_bias: bool = True,
        pool_heads: int = 4,
        readout_rank: int = 16,
        n_aux_tasks: int = 0,
        aux_latents: int = 4,
        aux_connect_start: float = 5.0,
        aux_connect_epochs: float = 5.0,
        aux_task_map: Optional[List[int]] = None,
        aux_loss_fade: bool = True,
        aux_write_back: bool = True,
        head_latents: str = "all",
        n_shared_latents: int = 25,
        writeback_mlp_ratio: int = 4,
        post_read_blocks: int = 1,
        cross_task_start: float = 10.0,
        cross_task_epochs: float = 5.0,
        local_blocks: int = 2,
        local_k: int = 24,
        local_time_weight: Optional[float] = None,
        local_mlp_ratio: int = 2,
        writeback_neighbors: bool = True,
        output_gate: bool = True,
        gate_rank: int = 16,
        refine_cycles: int = 1,
        post_writeback_local_blocks: int = 1,
        intermediate_stage: Optional[str] = "writeback",
        intermediate_hidden: int = 64,
        intermediate_detach: bool = False,
        intermediate_reads_task: Optional[int] = None,
        intermediate_reads_aux: Optional[List[int]] = None,
        intermediate_reads_shared: bool = False,
        position_scale: Union[float, List[float]] = 500.0,
        position_offset: Union[float, List[float]] = 0.0,
        time_scale: float = 3.0e4,
        time_offset: float = 0.0,
        direction_points_to_source: bool = True,
        track_speed: float = SPEED_OF_LIGHT,
        phase_index: Optional[float] = 1.3195, # Default for IceCube Ice
        group_index: Optional[float] = 1.356, # Default for IceCube Ice
        geo_length: float = 100.0,
        geo_time: float = 100.0,
        aux_reads_shared: bool = False,
        aux_heads_read_shared: bool = False,
    ) -> None:
        """Construct `MultiTaskBundleRejection`.

        Args:
            n_features: Number of input features per pulse.
            dropout: Dropout probability (training only).
            hidden_dim: Latent feature dimension `D`.
            num_heads: Heads in the latent self-attention (must divide
                `hidden_dim`).
            pulse_dim: Width `P` of the pulse stream and of all attention
                between latents and pulses (divisible by `cross_heads`).
            cross_heads: Query heads in every latent-pulse and local
                attention.
            kv_heads: Key/value heads shared by the query heads (must divide
                `cross_heads`).
            n_latents: Latent tokens owned by each task.
            latent_blocks: Latent self-attention layers before the
                write-back.
            mlp_ratio: MLP expansion ratio in the latent layers.
            mlp_type: Feed-forward network of the latent layers, the local
                layers and the write-back: `"gelu"` (default) or `"swiglu"`
                (gated, about the same size; see `make_mlp`).
            qk_norm: Normalised queries and keys, with a learned
                temperature per head, in the latent self-attention
                (`QKNormAttention`).
            drop_path: Drop-path (stochastic depth) probability of the
                latent self-attention layers (training only).
            n_wavelengths: Wavelengths of the fixed Fourier ladder of the
                node embedding (shared by x, y, z; the same as durations
                for t).
            wavelength_range: Shortest and longest wavelength of the ladder
                in metres (spaced geometrically). The longest should cover
                the detector's extent.
            speed_of_light: Metres per nanosecond relating the time ladder
                to the space ladder (about 0.22 for light in ice). Also the
                light speed of the space-time bias and the neighbour search
                when neither `group_index` nor `phase_index` is given.
            position_columns: Columns of `x` holding x, y, z (default
                `[0, 1, 2]`).
            time_column: Column of `x` holding the time (default 3).
            readout: `"flatten"`, `"lowrank"` or `"attention"`.
            out_dim: Output dimension per task (`None`: `hidden_dim`).
            n_tasks: Number of tasks; the output is `[B, n_tasks * out_dim]`.
            spacetime_bias: Add the learned space-time anchor bias to every
                latent-pulse attention.
            pool_heads: Heads of the attention pools (must divide
                `hidden_dim`).
            readout_rank: Numbers kept per latent for `readout="lowrank"`.
            n_aux_tasks: Auxiliary latent groups (`0` disables them).
            aux_latents: Latents per auxiliary group.
            aux_connect_start: Epoch at which auxiliary latents start to
                connect.
            aux_connect_epochs: Epochs over which they connect.
            aux_task_map: Final-task index per auxiliary group (`-1`: none);
                a mapped group joins that task's readout as it connects.
            aux_loss_fade: Scale the auxiliary losses by `1 - g`.
            aux_write_back: Auxiliary latents write back and take read 2
                from the start (`False`: full isolation until connected).
            head_latents: `"own"`, `"all"` or `"own+all"`.
            n_shared_latents: Latents owned by no task, read by every head.
            writeback_mlp_ratio: Hidden ratio of the pulse MLP after the
                write-back (`0` disables it).
            post_read_blocks: Latent self-attention layers after read 2.
            cross_task_start: Epoch at which task heads start reading other
                tasks' latents (`head_latents` "all" / "own+all").
            cross_task_epochs: Epochs over which that access fades in (`0`:
                switches on at `cross_task_start`).
            local_blocks: Local attention layers before read 1.
            local_k: Geometric neighbours per node (including itself).
            local_time_weight: Weight of t relative to x, y, z in the
                neighbour distance. `None` (default) derives it from the
                light speed in the medium, `c / group_index` (or
                `speed_of_light` without refractive indices), as
                `speed * time_scale / position_scale`, so the neighbour
                search and the space-time bias share one light-travel
                frame (about 13 for 30 us and 500 m in ice).
            local_mlp_ratio: Hidden ratio of the MLP in each local layer.
            writeback_neighbors: The write-back also attends to each node's
                neighbours, in the same softmax.
            output_gate: Low-rank sigmoid gates on the local attention and
                write-back outputs.
            gate_rank: Rank of those gates.
            refine_cycles: Repetitions of latent blocks, write-back and read
                2 (shared weights).
            post_writeback_local_blocks: Local attention layers after each
                write-back (own weights; needs `local_blocks > 0`).
            intermediate_stage: `None` (off) or `"writeback"` (see the
                module docstring).
            intermediate_hidden: Hidden width of the intermediate head.
            intermediate_detach: Stop gradients from the network into the
                intermediate head through the geometry features.
            intermediate_reads_task: Final task whose latents the
                `"writeback"` intermediate head reads (its own latents plus
                its auxiliary groups, see `intermediate_reads_aux`). `None`
                (default) and no `intermediate_reads_aux`: the head reads
                all task and shared latents.
            intermediate_reads_aux: Auxiliary groups the intermediate head
                reads. Defaults to the groups mapped to
                `intermediate_reads_task` in `aux_task_map`.
            intermediate_reads_shared: With `intermediate_reads_task` or
                `intermediate_reads_aux`, the head also reads the shared
                latents (the default selection reads them anyway).
            position_scale: Metres per input position unit (one number or
                three): `metres = x * scale + offset`.
            position_offset: Metres offset of the input positions.
            time_scale: Nanoseconds per input time unit.
            time_offset: Nanoseconds offset of the input times.
            direction_points_to_source: The direction label points back to
                the source (graphnet's convention).
            track_speed: Speed of the track in metres per ns.
            phase_index: Phase refractive index of the ice (sets the
                Cherenkov angle); `None`: time of closest approach.
            group_index: Group refractive index (default `phase_index`).
            geo_length: Length scale in metres for the distance features.
            geo_time: Time scale in ns for the timing-residual feature.
            aux_reads_shared: Auxiliary latents may attend to the shared
                latents (one way) before they connect.
            aux_heads_read_shared: Auxiliary heads read their group plus the
                shared latents.
        """
        # Coordinate columns: every part of the model that needs positions
        # or time derives its columns from these two arguments.
        if position_columns is None:
            position_columns = [0, 1, 2]
        position_columns = [int(c) for c in position_columns]
        if (
            len(position_columns) != 3
            or len(set(position_columns)) != 3
            or not all(0 <= c < n_features for c in position_columns)
        ):
            raise ValueError(
                "`position_columns` needs 3 distinct valid columns (x, y, z)."
            )
        if (
            not 0 <= time_column < n_features
            or time_column in position_columns
        ):
            raise ValueError(
                "`time_column` must be a valid column other than the "
                "position columns."
            )
        space_time = position_columns + [time_column]
        if hidden_dim % num_heads != 0:
            raise ValueError("`hidden_dim` must be divisible by `num_heads`.")
        if kv_heads < 1 or cross_heads % kv_heads != 0:
            raise ValueError("`kv_heads` must divide `cross_heads`.")
        if pulse_dim % cross_heads != 0:
            raise ValueError("`pulse_dim` must be divisible by `cross_heads`.")
        if n_tasks < 1:
            raise ValueError("`n_tasks` must be at least 1.")
        if n_latents < 1:
            raise ValueError("`n_latents` must be at least 1.")
        if mlp_type not in MLP_TYPES:
            raise ValueError(f"`mlp_type` must be one of {MLP_TYPES}.")
        if not 0.0 <= drop_path < 1.0:
            raise ValueError("`drop_path` must be in [0, 1).")
        if readout not in ("flatten", "lowrank", "attention"):
            raise ValueError(
                '`readout` must be "flatten", "lowrank" or "attention".'
            )
        if pool_heads < 1 or hidden_dim % pool_heads != 0:
            raise ValueError("`pool_heads` must divide `hidden_dim`.")
        if readout_rank < 1:
            raise ValueError("`readout_rank` must be at least 1.")
        if n_aux_tasks < 0:
            raise ValueError("`n_aux_tasks` must not be negative.")
        if n_aux_tasks > 0:
            if aux_latents < 1:
                raise ValueError("`aux_latents` must be at least 1.")
            if aux_connect_epochs <= 0:
                raise ValueError("`aux_connect_epochs` must be positive.")
        if aux_task_map is not None:
            if len(aux_task_map) != n_aux_tasks:
                raise ValueError(
                    "`aux_task_map` needs one entry per auxiliary task."
                )
            if any(t < -1 or t >= n_tasks for t in aux_task_map):
                raise ValueError("`aux_task_map` entry out of range.")
        if n_shared_latents < 0:
            raise ValueError("`n_shared_latents` must not be negative.")
        if (aux_reads_shared or aux_heads_read_shared) and (
            n_aux_tasks == 0 or n_shared_latents == 0
        ):
            raise ValueError(
                "Auxiliary access to shared latents needs `n_aux_tasks > 0` "
                "and `n_shared_latents > 0`."
            )
        if writeback_mlp_ratio < 0:
            raise ValueError("`writeback_mlp_ratio` must not be negative.")
        if post_read_blocks < 0:
            raise ValueError("`post_read_blocks` must not be negative.")
        if head_latents not in ("own", "all", "own+all"):
            raise ValueError(
                '`head_latents` must be "own", "all" or "own+all".'
            )
        if cross_task_start < 0 or cross_task_epochs < 0:
            raise ValueError("Cross-task schedule values must be >= 0.")
        if head_latents == "own" and (cross_task_start or cross_task_epochs):
            raise ValueError(
                "The cross-task schedule needs `head_latents` 'all' or "
                "'own+all'."
            )
        if local_blocks < 0 or local_k < 1 or local_mlp_ratio < 1:
            raise ValueError(
                "Need `local_blocks >= 0`, `local_k >= 1` and "
                "`local_mlp_ratio >= 1`."
            )
        if local_time_weight is not None and local_time_weight <= 0:
            raise ValueError("`local_time_weight` must be positive.")
        if gate_rank < 1:
            raise ValueError("`gate_rank` must be at least 1.")
        if refine_cycles < 1:
            raise ValueError("`refine_cycles` must be at least 1.")
        if post_writeback_local_blocks < 0:
            raise ValueError(
                "`post_writeback_local_blocks` must not be negative."
            )
        if post_writeback_local_blocks > 0 and local_blocks == 0:
            raise ValueError(
                "`post_writeback_local_blocks > 0` needs `local_blocks > 0`."
            )
        if intermediate_stage not in (None, "writeback"):
            raise ValueError(
                '`intermediate_stage` must be None or "writeback".'
            )
        if intermediate_hidden < 1:
            raise ValueError("`intermediate_hidden` must be at least 1.")
        if intermediate_stage != "writeback" and (
            intermediate_reads_task is not None
            or intermediate_reads_aux is not None
        ):
            raise ValueError(
                "`intermediate_reads_task` / `intermediate_reads_aux` need "
                '`intermediate_stage="writeback"`.'
            )
        if intermediate_reads_task is not None and not (
            0 <= intermediate_reads_task < n_tasks
        ):
            raise ValueError("`intermediate_reads_task` out of range.")
        if intermediate_reads_aux is not None and (
            len(intermediate_reads_aux) == 0
            or len(set(intermediate_reads_aux)) != len(intermediate_reads_aux)
            or not all(0 <= j < n_aux_tasks for j in intermediate_reads_aux)
        ):
            raise ValueError(
                "`intermediate_reads_aux` needs distinct auxiliary task "
                "indices."
            )
        if intermediate_reads_shared and (
            intermediate_stage != "writeback" or n_shared_latents == 0
        ):
            raise ValueError(
                "`intermediate_reads_shared` needs "
                '`intermediate_stage="writeback"` and `n_shared_latents > 0`.'
            )
        pos_scale_list = _per_axis(position_scale, "position_scale")
        pos_offset_list = _per_axis(position_offset, "position_offset")
        if min(pos_scale_list) <= 0:
            raise ValueError("`position_scale` must be positive.")
        if min(time_scale, track_speed, geo_length, geo_time) <= 0:
            raise ValueError(
                "`time_scale`, `track_speed`, `geo_length` and `geo_time` "
                "must be positive."
            )
        if group_index is not None and phase_index is None:
            raise ValueError("`group_index` needs `phase_index`.")

        cherenkov_delay(track_speed, phase_index, group_index)  # checks

        # Light speed in the medium (m/ns): the group velocity if an index
        # is given. The space-time bias and the neighbour search both use
        # it, so they share one light-travel frame.
        ice_index = group_index if group_index is not None else phase_index
        light_speed = (
            SPEED_OF_LIGHT / ice_index if ice_index is not None else speed_of_light
        )
        # Metres of light travel per input time unit, over metres per input
        # position unit: the weight of t against x, y, z in the neighbour
        # search (about 13 for 30 us and 500 m in ice).
        if local_time_weight is None:
            local_time_weight = light_speed * time_scale / pos_scale_list[0]

        out_dim = hidden_dim if out_dim is None else out_dim
        super().__init__(n_features, out_dim * n_tasks)

        self.n_features = n_features
        self.n_tasks = n_tasks
        self.n_latents = n_latents
        self.n_shared_latents = n_shared_latents
        self.n_core = n_tasks * n_latents + n_shared_latents
        self.hidden_dim = hidden_dim
        self.task_out_dim = out_dim
        self.readout = readout
        self.readout_rank = readout_rank
        self.pool_heads = pool_heads
        self.head_latents = head_latents
        self.position_columns = list(position_columns)
        self.time_column = int(time_column)
        self._spacetime_columns = list(space_time)
        self.local_time_weight = float(local_time_weight)

        # Units of the inputs and of the intermediate track estimate (also
        # read by the training wrapper).
        self.intermediate_stage = intermediate_stage
        self.position_scale = pos_scale_list
        self.position_offset = pos_offset_list
        self.time_scale = float(time_scale)
        self.time_offset = float(time_offset)
        self.direction_points_to_source = bool(direction_points_to_source)
        self.track_speed = float(track_speed)
        self.phase_index = phase_index
        self.group_index = group_index
        self.geo_length = float(geo_length)

        # Fixed Fourier ladder in metres; the embedding takes one scale for
        # x, y and z.
        if len(set(pos_scale_list)) != 1:
            raise ValueError(
                "The node embedding needs the same `position_scale` for x, "
                f"y and z, got {pos_scale_list}."
            )
        self.embedding = SensorEmbedding(
            n_features,
            pulse_dim,
            space_columns=self.position_columns,
            time_column=self.time_column,
            n_wavelengths=n_wavelengths,
            wavelength_range=tuple(wavelength_range),
            space_scale=pos_scale_list[0],
            time_scale=self.time_scale,
            speed_of_light=speed_of_light,
        )

        # Latents: task t owns rows [t * n_latents, (t + 1) * n_latents),
        # then the shared latents, then the auxiliary groups.
        self.latents = nn.Parameter(
            torch.randn(n_tasks * n_latents, hidden_dim) * 0.02
        )
        self.shared_latents: Optional[nn.Parameter] = None
        if n_shared_latents > 0:
            self.shared_latents = nn.Parameter(
                torch.randn(n_shared_latents, hidden_dim) * 0.02
            )

        # Training-only machinery: auxiliary latents and heads, the gates
        # and the training progress that drives them (`TrainingScheduler`).
        self._init_training(
            n_aux_tasks=n_aux_tasks,
            aux_latents=aux_latents,
            aux_task_map=aux_task_map,
            aux_connect_start=aux_connect_start,
            aux_connect_epochs=aux_connect_epochs,
            aux_loss_fade=aux_loss_fade,
            aux_write_back=aux_write_back,
            aux_reads_shared=aux_reads_shared,
            aux_heads_read_shared=aux_heads_read_shared,
            cross_task_start=cross_task_start,
            cross_task_epochs=cross_task_epochs,
        )
        n_all = self.n_core + self.n_aux_tasks * self.n_aux_latents

        # Local attention on the nodes.
        self._compiled_paths = False

        def local_layers(n: int) -> nn.ModuleList:
            return nn.ModuleList(
                [
                    SparseNodeAttention(
                        pulse_dim,
                        cross_heads,
                        kv_heads,
                        local_mlp_ratio,
                        dropout,
                        output_gate=output_gate,
                        gate_rank=gate_rank,
                        mlp_type=mlp_type,
                    )
                    for _ in range(n)
                ]
            )

        self.local_blocks = local_layers(local_blocks)
        self.local_norm = nn.LayerNorm(pulse_dim) if local_blocks else None
        self.post_local_blocks = local_layers(post_writeback_local_blocks)
        self.post_local_norm = (
            nn.LayerNorm(pulse_dim) if post_writeback_local_blocks else None
        )
        # Neighbours of every node, for the local layers and the write-back.
        self.writeback_neighbors = writeback_neighbors
        self.uses_neighbours = local_blocks > 0 or writeback_neighbors
        self.planner: Optional[NeighbourPlanner] = None
        if self.uses_neighbours:
            self.planner = NeighbourPlanner(
                position_columns=self.position_columns,
                time_column=self.time_column,
                time_weight=self.local_time_weight,
                k=local_k,
            )

        # Intermediate track estimate (direction, vertex, vertex time).
        self.intermediate: Optional[IntermediateTrack] = None
        if intermediate_stage == "writeback":
            self.intermediate = IntermediateTrack(
                hidden_dim,
                pulse_dim,
                hidden=intermediate_hidden,
                pool_heads=pool_heads,
                position_columns=self.position_columns,
                time_column=self.time_column,
                position_scale=pos_scale_list,
                position_offset=pos_offset_list,
                time_scale=self.time_scale,
                time_offset=self.time_offset,
                direction_points_to_source=self.direction_points_to_source,
                track_speed=self.track_speed,
                phase_index=phase_index,
                group_index=group_index,
                geo_length=geo_length,
                geo_time=geo_time,
                detach=intermediate_detach,
            )
            # Latents the head reads: a task's own latents and auxiliary
            # groups (plus the shared latents with
            # `intermediate_reads_shared`), or by default every task and
            # shared latent.
            read_aux = intermediate_reads_aux
            if read_aux is None and intermediate_reads_task is not None:
                read_aux = self._aux_for_task[intermediate_reads_task]
            if intermediate_reads_task is None and read_aux is None:
                rows = list(range(self.n_core))
            else:
                rows = []
                if intermediate_reads_task is not None:
                    start = intermediate_reads_task * n_latents
                    rows += range(start, start + n_latents)
                if intermediate_reads_shared:
                    rows += range(n_tasks * n_latents, self.n_core)
                for j in read_aux or []:
                    start = self.n_core + j * aux_latents
                    rows += range(start, start + aux_latents)
            self.register_buffer(
                "intermediate_index",
                torch.tensor(rows, dtype=torch.long),
                persistent=False,
            )

        # Reads, latent layers and write-back.
        self.cross_attn = LatentCrossAttention(
            hidden_dim, pulse_dim, cross_heads, kv_heads, dropout
        )
        # Latent self-attention: pre-norm graphnet `Block`s, with dropout on
        # the attention weights and output and the MLP hidden layer and
        # output (as in a pre-norm `nn.TransformerEncoderLayer`).
        block = dict(
            input_dim=hidden_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_drop=dropout,
            proj_drop=dropout,
            mlp_hidden_drop=dropout,
            drop_path=drop_path,
            qk_norm=qk_norm,
            mlp_type=mlp_type,
        )
        self.latent_blocks = nn.Sequential(
            *[Block(**block) for _ in range(latent_blocks)]
        )
        self.write_back = FusedWriteBack(
            hidden_dim,
            pulse_dim,
            cross_heads,
            kv_heads,
            dropout,
            mlp_ratio=writeback_mlp_ratio,
            output_gate=output_gate,
            gate_rank=gate_rank,
            neighbours=writeback_neighbors,
            mlp_type=mlp_type,
        )
        self.cross_attn_2 = LatentCrossAttention(
            hidden_dim, pulse_dim, cross_heads, kv_heads, dropout
        )
        self.post_read_blocks = nn.Sequential(
            *[Block(**block) for _ in range(post_read_blocks)]
        )
        self.refine_cycles = refine_cycles
        self.spacetime = (
            LatentAnchorBias(
                n_all,
                cross_heads,
                hidden_dim,
                axis_scale=pos_scale_list[0],
                time_scale=self.time_scale,
                speed=light_speed,
                length_scale=self.geo_length,
                n_biases=3,  # read 1, write-back, read 2
            )
            if spacetime_bias
            else None
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

        # Readout: one head per task, reading its own latents, the shared
        # latents and its mapped auxiliary groups ("own"), or every latent
        # ("all"); "own+all" adds a per-task attention summary of every
        # latent before the head's activation.
        def task_rows(task: int) -> Optional[List[int]]:
            if head_latents == "all":
                return None
            rows = list(range(task * n_latents, (task + 1) * n_latents))
            rows += range(n_tasks * n_latents, self.n_core)  # shared
            for j in self._aux_for_task[task]:
                start = self.n_core + j * aux_latents
                rows += range(start, start + aux_latents)
            return rows

        self.task_readout = LatentReadout(
            hidden_dim,
            out_dim,
            [task_rows(t) for t in range(n_tasks)],
            n_all,
            readout=readout,
            pool_heads=pool_heads,
            readout_rank=readout_rank,
            summaries=head_latents == "own+all",
        )

    # ------------------------------------------------------- compilation
    def compile_hot_paths(
        self, cache_size_limit: int = 64, cache_dir: Optional[str] = None
    ) -> None:
        """Compile the node-side hot paths with `torch.compile` (opt-in).

        Compiles the local attention layers, the write-back and the
        space-time features. Call once after
        construction (and after loading weights). Warm up with the largest
        batch first; training and evaluation compile separate graphs, and
        the space-time features compile separately with and without the
        anchor shift (read 1 and the later attentions). Call
        `decompile_hot_paths()` before pickling the whole model.

        Args:
            cache_size_limit: Minimum dynamo cache size per function.
            cache_dir: Directory for inductor's on-disk cache (also turns on
                the FX graph cache).
        """
        if self._compiled_paths:
            return
        # pylint: disable=protected-access
        if cache_dir is not None:
            import torch._inductor.config as inductor_config

            os.makedirs(cache_dir, exist_ok=True)
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
            inductor_config.fx_graph_cache = True
        torch._dynamo.config.cache_size_limit = max(
            torch._dynamo.config.cache_size_limit, cache_size_limit
        )
        for block in (*self.local_blocks, *self.post_local_blocks):
            block.forward = torch.compile(block.forward)  # type: ignore
        self.write_back.forward = torch.compile(  # type: ignore
            self.write_back.forward
        )
        if self.spacetime is not None:
            self.spacetime.features = torch.compile(  # type: ignore
                self.spacetime.features
            )
        self._compiled_paths = True

    def decompile_hot_paths(self) -> None:
        """Undo `compile_hot_paths` (e.g. before pickling the model)."""
        for block in (
            *self.local_blocks,
            *self.post_local_blocks,
            self.write_back,
        ):
            block.__dict__.pop("forward", None)
        if self.spacetime is not None:
            self.spacetime.__dict__.pop("features", None)
        self._compiled_paths = False

    @torch.jit.ignore
    def no_weight_decay(self) -> Set[str]:
        """Learned tokens, anchors and pool queries: no weight decay."""
        names = {"latents", "cross_attn.null_kv", "cross_attn_2.null_kv"}
        optional = {
            "aux_latents": self.aux_latents is not None,
            "shared_latents": self.shared_latents is not None,
            "intermediate.pool.query": self.intermediate is not None,
        }
        if self.spacetime is not None:
            optional["spacetime.anchors"] = True
            optional["spacetime.log_speed"] = True
        names.update(name for name, on in optional.items() if on)
        names.update(
            name
            for name, _ in self.named_parameters()
            if name.endswith((".pool.query", ".0.query"))  # pool queries
        )
        return names

    # -------------------------------------------------------- inference
    # -------------------------------------- intermediate track estimate
    def _intermediate_geometry(
        self, x: Tensor, lat: Tensor, node_event: Tensor
    ) -> Tensor:
        """Estimate the track from the selected latents; its geometry.

        Returns the per-DOM geometry features of the estimated track,
        projected to the pulse width (added to the nodes), `[N, P]`.
        """
        assert self.intermediate is not None
        read = lat.index_select(1, self.intermediate_index)
        geometry, raw = self.intermediate(x, read, node_event)
        self._record_intermediate(raw)
        return geometry

    # ---------------------------------------------------- forward steps
    @staticmethod
    def _local_attention(
        pulses: Tensor,
        plan: tuple,
        blocks: nn.ModuleList,
        norm: Optional[nn.LayerNorm],
    ) -> Tensor:
        """Local attention layers on the nodes, then an optional norm."""
        for block in blocks:
            pulses = block(pulses, *plan)
        return pulses if norm is None else norm(pulses)

    def _latent_queries(self) -> Tensor:
        """All learned latents, `[S, D]`: task, shared, then auxiliary."""
        parts = (self.latents, self.shared_latents, self.aux_latents)
        return torch.cat([p for p in parts if p is not None])

    @staticmethod
    def _read(
        attn: LatentCrossAttention,
        latents: Tensor,
        pulses: Tensor,
        layout: PaddedLayout,
        bias: Optional[Tensor],
    ) -> Tensor:
        """Latents cross-attend to the nodes (read 1 or read 2)."""
        k, v = attn.kv(
            pulses, layout.n_events, layout.max_len, layout.flat_idx
        )
        return attn.read(latents, k, v, layout.mask, layout.n_events, bias)

    def _latent_layers(self, blocks: nn.Sequential, lat: Tensor) -> Tensor:
        """Latent self-attention (masked between groups until connected)."""
        mask = self._latent_mask(lat)
        for block in blocks:
            lat = block(lat, attn_mask=mask)
        return lat

    def _spacetime_frame(
        self, x: Tensor, layout: PaddedLayout
    ) -> Optional[Tensor]:
        """Event-centred (m, ns) coordinates `[B, S, 4]`, or `None`."""
        if self.spacetime is None:
            return None
        pos = layout.to_dense(x[:, self._spacetime_columns])
        return self.spacetime.centred(pos, layout.valid())

    def _spacetime_biases(
        self,
        rel: Optional[Tensor],
        lat: Optional[Tensor],
        layout: PaddedLayout,
    ) -> tuple:
        """Space-time biases: read 1 for `lat=None`, else write-back, read 2.

        Returns `(read 1, None)` without latents and `(write-back, read 2)`
        with them; the anchors shift with the latent state once there is
        one. All `None` without `spacetime_bias`.
        """
        if self.spacetime is None or rel is None:
            return None, None
        valid = layout.valid()
        padding = None if valid is None else ~valid

        def read(phi: Tensor, index: int) -> Tensor:
            # The reads' keys start with the null slot: no bias there.
            bias = self.spacetime.bias(phi, index, padding_mask=padding)
            return F.pad(bias, (1, 0))

        if lat is None:
            return read(self.spacetime.features(rel), 0), None
        phi = self.spacetime.features(rel, self.spacetime.anchor_shift(lat))
        return self.spacetime.bias(phi, 1, transpose=True), read(phi, 2)

    # ---------------------------------------------------------- readout
    def _task_outputs(self, lat: Tensor) -> Tensor:
        """Run the task heads on the final latents `[B, S, D]`.

        The fade-in weights come from the training gates (`TrainingScheduler`):
        for "all", every head weights every latent; for "own" / "own+all",
        a head weights its mapped auxiliary groups and the summaries weight
        every latent.
        """
        all_weights = self._readout_weights(lat)  # [T, S] or None
        if self.head_latents == "all":
            weights = None if all_weights is None else list(all_weights)
        else:
            weights = [
                self._mapped_aux_weights(t, self.task_readout.n_inputs[t], lat)
                for t in range(self.n_tasks)
            ]
        summary = all_weights if self.head_latents == "own+all" else None
        return self.task_readout(lat, weights, summary)

    # ---------------------------------------------------------- forward
    def forward(self, data: Data) -> Tensor:
        """Apply learnable forward pass.

        Args:
            data: Batched graph data; uses `data.x` (`[N, n_features]`) and
                `data.batch`.

        Returns:
            Event-level representation of shape `[B, n_tasks * out_dim]`.
        """
        x = data.x.to(self.latents.dtype)
        layout = PaddedLayout.from_batch(
            data.batch, x.shape[0], getattr(data, "num_graphs", None), x.device
        )
        node_event = layout.node_event()
        pulses = self.embedding(x)  # [N, P]

        # Local attention among the nodes; the plan holds their neighbours.
        plan: Optional[tuple] = None
        if self.planner is not None and pulses.shape[0] > 0:
            plan = self.planner(x, layout)
            pulses = self._local_attention(
                pulses, plan, self.local_blocks, self.local_norm
            )

        # Space-time frame (event-centred, metres and ns) and the read 1
        # bias, which uses the base anchors: no event information yet.
        rel = self._spacetime_frame(x, layout)
        bias_read_1, _ = self._spacetime_biases(rel, None, layout)

        # Read 1: every latent queries the embedded nodes.
        lat = self._read(
            self.cross_attn,
            self._latent_queries(),
            pulses,
            layout,
            bias_read_1,
        )  # [B, S, D]

        for cycle in range(self.refine_cycles):
            lat = self._latent_layers(self.latent_blocks, lat)
            if cycle == 0 and self.intermediate_stage == "writeback":
                geometry = self._intermediate_geometry(x, lat, node_event)
                pulses = pulses + geometry.to(pulses.dtype)

            # Write-back and read 2 biases: the anchors are shifted by the
            # current latents, which have already read the event.
            bias_write, bias_read_2 = self._spacetime_biases(rel, lat, layout)

            # Write-back: the nodes gather event context from the latents.
            write_lat, write_bias = self._writeback_inputs(lat, bias_write)
            node_ctx = None
            if plan is not None and self.writeback_neighbors:
                node_ctx = plan
            pulses = self.write_back(
                pulses, write_lat, layout, node_ctx, write_bias
            )

            # Local attention on the context-aware nodes.
            if plan is not None and self.post_local_norm is not None:
                pulses = self._local_attention(
                    pulses, plan, self.post_local_blocks, self.post_local_norm
                )

            # Read 2: the latents read the updated nodes.
            new = self._read(
                self.cross_attn_2, lat, pulses, layout, bias_read_2
            )
            lat = self._connect_read_2(lat, new)

        lat = self.out_norm(self._latent_layers(self.post_read_blocks, lat))
        self._auxiliary_outputs(lat)  # training only (auxiliary losses)
        return self._task_outputs(lat)
