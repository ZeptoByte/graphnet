"""
Training-only Components of the Multitask Latent Transformer (`mt_br.py`).
"""

import math
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from graphnet.models.transformer.latent_readout import ReadoutHead

class TrainingScheduler:
    """Training-only parts of `MultiTaskBundleRejection`.

    `TrainingScheduler` holds the training-only components of
    `MultiTaskBundleRejection` (`mt_br.py`):
    1. Training progress for scheduling (gates, etc.)
    2. Auxiliary latent groups and their task heads
    3. Outputs collected for the training-only model components
       (`AuxiliaryLatentModel`): auxiliary and intermediate outputs

    The forward pass calls the hooks below; each returns its input
    unchanged (or `None`) once the gates are open.

    The model using it must be an `nn.Module` (a graphnet `Model`) and
    define `n_tasks`, `n_latents`, `n_shared_latents`, `n_core`,
    `hidden_dim`, `task_out_dim`, `head_latents`, `readout`, `pool_heads`
    and `readout_rank` before calling `_init_training`.
    """

    # ------------------------------------------------------------ setup
    def _init_training(
        self,
        n_aux_tasks: int,
        aux_latents: int,
        aux_task_map: Optional[List[int]],
        aux_connect_start: float,
        aux_connect_epochs: float,
        aux_loss_fade: bool,
        aux_write_back: bool,
        aux_reads_shared: bool,
        aux_heads_read_shared: bool,
        cross_task_start: float,
        cross_task_epochs: float,
    ) -> None:
        """Auxiliary latents and heads, gate schedules and output buffers."""
        n_main, n_core = self.n_tasks * self.n_latents, self.n_core
        self.n_aux_tasks = n_aux_tasks
        self.n_aux_latents = aux_latents if n_aux_tasks > 0 else 0
        self.aux_connect_start = float(aux_connect_start)
        self.aux_connect_epochs = float(aux_connect_epochs)
        self.aux_loss_fade = aux_loss_fade
        self.aux_write_back = aux_write_back
        self.aux_reads_shared = aux_reads_shared
        self.aux_heads_read_shared = aux_heads_read_shared
        self.cross_task_start = float(cross_task_start)
        self.cross_task_epochs = float(cross_task_epochs)

        # Auxiliary latents follow the task and shared latents. Group `j`
        # is mapped to final task `aux_task_map[j]` (`-1`: none).
        task_map = aux_task_map or [-1] * n_aux_tasks
        self._aux_for_task = [
            [j for j, t in enumerate(task_map) if t == i]
            for i in range(self.n_tasks)
        ]
        n_aux_total = n_aux_tasks * self.n_aux_latents
        self.aux_latents: Optional[nn.Parameter] = None
        self.aux_heads: Optional[nn.ModuleList] = None
        if n_aux_tasks > 0:
            self.aux_latents = nn.Parameter(
                torch.randn(n_aux_total, self.hidden_dim) * 0.02
            )
            self.aux_out_dim = self.task_out_dim
            n_read = aux_latents + (
                self.n_shared_latents if aux_heads_read_shared else 0
            )
            self.aux_heads = nn.ModuleList(
                [self._make_head(n_read) for _ in range(n_aux_tasks)]
            )
            # Latents that attend to each other before `g = 1`: within the
            # task and shared latents (group 0) and within each auxiliary
            # group (j + 1); with `aux_reads_shared`, auxiliary rows also
            # see the shared latents.
            groups = torch.cat(
                [
                    torch.zeros(n_core, dtype=torch.long),
                    torch.arange(1, n_aux_tasks + 1).repeat_interleave(
                        aux_latents
                    ),
                ]
            )
            same = groups[:, None] == groups[None, :]
            if aux_reads_shared:
                shared = torch.zeros_like(groups, dtype=torch.bool)
                shared[n_main:n_core] = True
                same = same | ((groups > 0)[:, None] & shared[None, :])
            self.register_buffer("_same_group", same, persistent=False)

        # Readout category of every latent for every task head: 0 own or
        # shared, 1 another task's, 2 auxiliary mapped to this task, 3 other
        # auxiliary. Weighted 1, h, g and g * h.
        categories = torch.ones(
            self.n_tasks, n_core + n_aux_total, dtype=torch.long
        )
        for t in range(self.n_tasks):
            categories[t, t * self.n_latents : (t + 1) * self.n_latents] = 0
            for j, mapped in enumerate(task_map):
                start = n_core + j * aux_latents
                categories[t, start : start + aux_latents] = (
                    2 if mapped == t else 3
                )
        categories[:, n_main:n_core] = 0
        self.register_buffer(
            "readout_categories", categories, persistent=False
        )

        # Training progress in epochs (persistent: a trained model keeps
        # its final gates), with a host copy so reading it needs no sync.
        self.register_buffer("training_progress", torch.zeros(()))
        self._progress_py: Optional[float] = None

        # Outputs collected for the training wrapper. Intermediate outputs
        # are buffered only when it asks (otherwise the graph would be kept
        # alive); auxiliary outputs in eval mode are for monitoring only.
        self._aux_buffer: List[List[Tensor]] = []
        self.collect_aux_in_eval = False
        self.aux_eval_outputs: Optional[List[Tensor]] = None
        self.collect_intermediate = False
        self._intermediate_buffer: List[Tensor] = []
        self.last_intermediate: Optional[Tensor] = None

    # ------------------------------------------------------------ gates
    def set_training_progress(self, epoch: float) -> None:
        """Set training progress in (fractional) epochs (drives the gates)."""
        self.training_progress.fill_(float(epoch))
        # Host copy (rounded like the float32 buffer): no GPU sync to read.
        self._progress_py = torch.tensor(
            float(epoch), dtype=torch.float32
        ).item()

    def _progress(self) -> float:
        """Training progress in epochs (host copy)."""
        if self._progress_py is None:
            self._progress_py = float(self.training_progress)
        return self._progress_py

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        """Load parameters and buffers, then refresh the host progress.

        Inference weights are saved without the auxiliary heads (see
        `drop_auxiliary_heads`). If they hold none, the heads are dropped
        first, so the weights load into a model built from its config.
        """
        if self.aux_heads is not None and not any(
            key.startswith(prefix + "aux_heads.") for key in state_dict
        ):
            self.drop_auxiliary_heads()
        super()._load_from_state_dict(  # type: ignore
            state_dict, prefix, *args, **kwargs
        )
        self._progress_py = None

    @property
    def aux_gate(self) -> float:
        """Connection gate `g` of the auxiliary latents, in `[0, 1]`."""
        if self.aux_latents is None:
            return 1.0
        gate = (self._progress() - self.aux_connect_start) / (
            self.aux_connect_epochs
        )
        return min(1.0, max(0.0, gate))

    @property
    def cross_task_gate(self) -> float:
        """Cross-task readout gate `h` in `[0, 1]` (0 for `"own"`)."""
        if self.head_latents == "own":
            return 0.0
        progress = self._progress()
        if self.cross_task_epochs <= 0.0:
            return 1.0 if progress >= self.cross_task_start else 0.0
        gate = (progress - self.cross_task_start) / self.cross_task_epochs
        return min(1.0, max(0.0, gate))

    @property
    def aux_loss_scale(self) -> float:
        """Weight of the auxiliary losses now (`0` once connected)."""
        if self.aux_heads is None or self.aux_gate >= 1.0:
            return 0.0
        return 1.0 - self.aux_gate if self.aux_loss_fade else 1.0

    # ---------------------------------------------------- forward hooks
    def _latent_mask(self, lat: Tensor) -> Optional[Tensor]:
        """Latent self-attention mask `[S, S]`: `log g` between groups.

        `None` without auxiliary latents or once `g = 1`.
        """
        gate = self.aux_gate
        if self.aux_latents is None or gate >= 1.0:
            return None
        log_g = math.log(gate) if gate > 0.0 else float("-inf")
        mask = torch.zeros(
            self._same_group.shape, dtype=lat.dtype, device=lat.device
        )
        return mask.masked_fill(~self._same_group, log_g)

    def _writeback_inputs(
        self, lat: Tensor, bias: Optional[Tensor]
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Latents (and their space-time bias) used in the write-back.

        Without `aux_write_back`, the auxiliary latents never write back.
        """
        if self.aux_latents is None or self.aux_write_back:
            return lat, bias
        n_core = self.n_core
        return lat[:, :n_core], None if bias is None else bias[..., :n_core]

    def _connect_read_2(self, old: Tensor, new: Tensor) -> Tensor:
        """Latents after read 2 (`old`: before it, `new`: after it).

        Without `aux_write_back`, the auxiliary latents take read 2 in only
        as they connect: `old + g * (new - old)`.
        """
        gate = self.aux_gate
        if self.aux_latents is None or self.aux_write_back or gate >= 1.0:
            return new
        n_core = self.n_core
        old_aux = old[:, n_core:]
        new_aux = old_aux + gate * (new[:, n_core:] - old_aux)
        return torch.cat([new[:, :n_core], new_aux], dim=1)

    def _readout_weights(self, lat: Tensor) -> Optional[Tensor]:
        """Fade-in weights `[T, S]` of every latent for every task head.

        For `head_latents` "all" / "own+all": own and shared latents 1,
        other tasks' `h`, mapped auxiliary `g`, other auxiliary `g * h`.
        `None` for "own" and once both gates are 1.
        """
        if self.head_latents == "own":
            return None
        cross, gate = self.cross_task_gate, self.aux_gate
        if cross >= 1.0 and gate >= 1.0:
            return None
        table = lat.new_tensor([1.0, cross, gate, gate * cross])
        return table[self.readout_categories]

    def _mapped_aux_weights(
        self, task: int, n_read: int, like: Tensor
    ) -> Optional[Tensor]:
        """Fade-in weights `[n_read]` of a `head_latents="own"` head.

        The head reads its own latents, the shared latents and then the
        auxiliary groups mapped to `task`, which get `g`; `None` without
        mapped groups or once `g = 1`. `like` gives dtype and device.
        """
        gate = self.aux_gate
        if not self._aux_for_task[task] or gate >= 1.0:
            return None
        weights = like.new_ones(n_read)
        weights[self.n_latents + self.n_shared_latents :] = gate
        return weights

    def _auxiliary_outputs(self, lat: Tensor) -> None:
        """Run the auxiliary heads (training, or monitoring in eval)."""
        if self.aux_heads is None:
            return
        collect = self.training and self.aux_loss_scale > 0.0
        monitor = not self.training and self.collect_aux_in_eval
        if not (collect or monitor):
            return
        shared = lat[:, self.n_tasks * self.n_latents : self.n_core]
        outputs = []
        for j, head in enumerate(self.aux_heads):
            start = self.n_core + j * self.n_aux_latents
            z = lat[:, start : start + self.n_aux_latents]
            if self.aux_heads_read_shared:
                z = torch.cat([z, shared], dim=1)
            outputs.append(head(z))
        if collect:
            self._aux_buffer.append(outputs)
        else:
            self.aux_eval_outputs = outputs

    # ------------------------------------------- outputs for the wrapper
    def reset_auxiliary_outputs(self) -> None:
        """Forget auxiliary and intermediate outputs collected."""
        self._aux_buffer = []
        self._intermediate_buffer = []

    def pop_auxiliary_outputs(self) -> Optional[List[Tensor]]:
        """Auxiliary head outputs since the last reset, one per aux task."""
        if not self._aux_buffer:
            return None
        calls, self._aux_buffer = self._aux_buffer, []
        return [torch.cat(parts, dim=0) for parts in zip(*calls)]

    def _make_head(self, n_in: int) -> ReadoutHead:
        """Auxiliary readout head (pooling, linear layer, GELU) for `n_in`
        latents, with the model's readout settings."""
        return ReadoutHead(
            n_in,
            self.hidden_dim,
            self.task_out_dim,
            self.readout,
            self.pool_heads,
            self.readout_rank,
        )

    def drop_auxiliary_heads(self) -> None:
        """Remove the auxiliary heads (keep the auxiliary latents)."""
        if self.aux_heads is not None and self.aux_gate < 1.0:
            self.warning(
                "Dropping auxiliary heads before the auxiliary latents are "
                f"fully connected (gate {self.aux_gate:.2f})."
            )
        self.aux_heads = None
        self._aux_buffer = []

    def pop_intermediate_outputs(self) -> Optional[Tensor]:
        """Raw intermediate head outputs `[B, 7]` since the last reset.

        Columns: direction (3), vertex position (3, input units) and vertex
        time (1, input units). Collected in training when
        `collect_intermediate` is set.
        """
        if not self._intermediate_buffer:
            return None
        calls, self._intermediate_buffer = self._intermediate_buffer, []
        return torch.cat(calls, dim=0)

    def _record_intermediate(self, raw: Tensor) -> None:
        """Keep the raw estimate for inspection and for the wrapper."""
        self.last_intermediate = raw.detach()
        if self.training and self.collect_intermediate:
            self._intermediate_buffer.append(raw)
