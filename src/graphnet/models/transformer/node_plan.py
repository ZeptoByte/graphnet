"""Neighbour plan and sparse attention for nodes of edgeless graphs.

For models whose input is the flat node features of each event
(`data.x: [N, F]`, events contiguous, `data.batch`) without edges, e.g.
DOM summaries. The edges are built on the fly, per event:

* `PaddedLayout`: how the flat nodes map onto padded per-event slots
  (`[N, C]` <-> `[B, S, C]`), built once per batch with `from_batch`.
* `NeighbourPlanner`: every node's neighbours, its `k` nearest nodes in
  space-time (a k-nearest-neighbour graph, as in `DynEdge`), and their
  offsets.
* `SparseNodeAttention`: a pre-norm attention layer in which every node
  attends to its neighbours (relative-geometry bias, see
  arXiv:1803.02155), followed by a residual MLP.
* `FusedWriteBack`: for latent models, every node attends in one softmax
  to its event's latent tokens and its neighbours (the write-back).

Usage:

    layout = PaddedLayout.from_batch(data.batch, len(x), n_events, x.device)
    plan = planner(x, layout)  # a `NodePlan`
    for block in blocks:  # `SparseNodeAttention`
        h = block(h, *plan)
"""

import math
from functools import partial
from typing import NamedTuple, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torch import Tensor

from graphnet.models.components.attention_blocks import make_mlp

# Activation of the node MLPs (`make_mlp` with `mlp_type="gelu"`).
_GELU_TANH = partial(nn.GELU, approximate="tanh")



def _stable_topk(
    x: Tensor, k: int, largest: bool = True
) -> Tuple[Tensor, Tensor]:
    """
    Tiebreak for nearest-neighbour search, stable against input order.
    Ensures consistent results across cpu and gpu
    """
    values, index = torch.sort(x, dim=-1, descending=largest, stable=True)
    return values[..., :k], index[..., :k]


def _pairwise_distances(a: Tensor, b: Tensor) -> Tensor:
    """`torch.cdist(a, b)` with its matrix product in full float32.

    When using TF32 (`torch.set_float32_matmul_precision("high")`),
    the accuracy of `cdist`'s matrix product is not accurate enough
    for the nearest-neighbor search in IceCube-like events.
    With TF32 enabled (`torch.set_float32_matmul_precision("high")`),
    thus it is computed with float32.
    """
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        return torch.cdist(a, b)
    finally:
        torch.set_float32_matmul_precision(previous)


def low_rank_gate(dim: int, rank: int) -> nn.Sequential:
    """Low-rank projection for a sigmoid output gate.
    
    The attention output is multiplied elementwise by `sigmoid` of this
    projection of the (normalised) query input, before the output
    projection (see arXiv:2505.06708); the projection is low rank to keep
    the gate cheap (see arXiv:2510.26692).
    
    """
    return nn.Sequential(
        nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim)
    )


class PaddedLayout:
    """How the flat nodes of a batch map onto padded per-event slots.

    Two padded views: a key/value buffer of length `max_len` per event,
    whose slot 0 is a null slot (e.g. for `LatentCrossAttention`) and whose
    slots `1..n_b` hold the event's nodes, and a node-only view of length
    `n_slots = max_len - 1`. Index tensors are `None` when all events have
    the same length (a reshape then suffices). Build it with `from_batch`.
    """

    def __init__(
        self,
        n_events: int,
        max_len: int,
        flat_idx: Optional[Tensor],
        mask: Optional[Tensor],
        node_idx: Optional[Tensor],
        starts: Tensor,
        n_nodes: int,
    ) -> None:
        """Store the layout."""
        self.n_events = n_events
        self.max_len = max_len
        self.flat_idx = flat_idx  # row in [B * max_len] (with null slot)
        self.mask = mask  # [B, max_len] bool, True = valid key
        self.node_idx = node_idx  # row in [B * (max_len - 1)]
        self.starts = starts  # [B] flat index of each event's first node
        self.n_nodes = n_nodes
        self._node_event: Optional[Tensor] = None  # cache, `node_event()`

    @property
    def n_slots(self) -> int:
        """Node slots per event, without the null slot."""
        return self.max_len - 1

    def valid(self) -> Optional[Tensor]:
        """Boolean `[B, n_slots]` mask of real nodes, `None` if all real."""
        return None if self.mask is None else self.mask[:, 1:]

    def to_dense(self, flat: Tensor) -> Tensor:
        """`[N, C]` -> `[B, n_slots, C]` (zeros in padding slots)."""
        channels = flat.shape[-1]
        if self.node_idx is None:
            return flat.view(self.n_events, self.n_slots, channels)
        dense = flat.new_zeros(self.n_events * self.n_slots, channels)
        dense.index_copy_(0, self.node_idx, flat)
        return dense.view(self.n_events, self.n_slots, channels)

    def to_flat(self, dense: Tensor) -> Tensor:
        """`[B, n_slots, C]` -> `[N, C]` (padding slots dropped)."""
        dense = dense.reshape(-1, dense.shape[-1])
        if self.node_idx is None:
            return dense
        return dense.index_select(0, self.node_idx)

    def node_event(self) -> Tensor:
        """Event index of every node, `[N]` (computed once, then cached)."""
        if self._node_event is None:
            events = torch.arange(self.n_events, device=self.starts.device)
            real = self.valid()
            if real is None:
                self._node_event = events.repeat_interleave(self.n_slots)
            else:
                self._node_event = events.repeat_interleave(
                    real.sum(dim=1), output_size=self.n_nodes
                )
        return self._node_event

    @classmethod
    def from_batch(
        cls,
        batch: Optional[Tensor],
        n_nodes: int,
        n_events: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> "PaddedLayout":
        """Layout of a batch from its node-to-event index.

        Args:
            batch: Event of every node, `[N]` (e.g. `data.batch`), events
                contiguous; `None` for a single event.
            n_nodes: Number of nodes `N`.
            n_events: Number of events (e.g. `data.num_graphs`); counted
                from `batch` if `None`.
            device: Device of the index tensors (default: `batch`'s).
        """
        if device is None:
            device = batch.device if batch is not None else torch.device("cpu")
        if batch is None:
            n_events = 1
        elif n_events is None:
            n_events = int(batch.max()) + 1 if n_nodes > 0 else 1

        if n_events == 1:
            zero = torch.zeros(1, dtype=torch.long, device=device)
            return cls(1, n_nodes + 1, None, None, None, zero, n_nodes)

        counts = torch.bincount(batch, minlength=n_events)  # [B]
        lo, hi = torch.stack(list(torch.aminmax(counts))).tolist()
        max_len = hi + 1
        if lo == hi:  # equal-length events: a reshape suffices
            starts = torch.arange(n_events, device=device) * hi
            return cls(n_events, max_len, None, None, None, starts, n_nodes)
        starts = torch.cumsum(counts, dim=0) - counts
        pos = torch.arange(n_nodes, device=device) - starts[batch]
        flat_idx = batch * max_len + pos + 1
        mask = torch.arange(max_len, device=device)[None, :] <= counts[:, None]
        node_idx = batch * (max_len - 1) + pos
        return cls(
            n_events, max_len, flat_idx, mask, node_idx, starts, n_nodes
        )


class NodePlan(NamedTuple):
    """Which nodes every node attends to (output of `NeighbourPlanner`).

    Unpacks into `SparseNodeAttention(h, *plan)`.
    """

    neighbours: Tensor  # [N, k] flat neighbour indices
    valid: Tensor  # [N, k] bool, False for missing neighbours
    offsets: Tensor  # [N, k, 4] neighbour minus node coordinates


class SparseNodeAttention(LightningModule):
    """Sparse attention among the nodes (pre-norm, residual).

    Every node attends to its neighbours of a `NodePlan`, as in the Point
    Transformer (see arXiv:2012.09164) and similar to `DynEdge`, with a
    relative-geometry bias on the scores and an offset term on the values
    (see arXiv:1803.02155). Queries come from the node; `num_heads` query
    heads share `kv_heads` key/value heads.
    Followed by an optional low-rank sigmoid output gate and a residual MLP
    (`make_mlp`).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        kv_heads: int,
        mlp_ratio: int,
        dropout: float,
        output_gate: bool,
        gate_rank: int,
        n_coords: int = 4,
        rel_hidden: int = 16,
        mlp_type: str = "gelu",
    ) -> None:
        """Construct `SparseNodeAttention`."""
        super().__init__()
        self.kv_heads = kv_heads
        self.group = num_heads // kv_heads
        self.head_dim = dim // num_heads
        self.kv_dim = kv_heads * self.head_dim
        self.dropout = dropout

        self.norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * self.kv_dim)
        self.rel = nn.Sequential(
            nn.Linear(n_coords, rel_hidden), nn.GELU(approximate="tanh")
        )
        self.rel_bias = nn.Linear(rel_hidden, num_heads)
        self.rel_value = nn.Linear(rel_hidden, self.kv_dim)
        self.gate = low_rank_gate(dim, gate_rank) if output_gate else None
        self.out_proj = nn.Linear(dim, dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = make_mlp(dim, mlp_ratio, mlp_type, _GELU_TANH, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: Tensor,
        neighbours: Tensor,
        valid: Tensor,
        offsets: Tensor,
    ) -> Tensor:
        """Update nodes `h` `[N, P]`.

        Args:
            h: Node representations, `[N, P]`.
            neighbours: Flat neighbour indices, `[N, k]`.
            valid: Boolean `[N, k]`, False for missing neighbours.
            offsets: Neighbour minus node coordinates, `[N, k, C]`.
        """
        n_nodes = neighbours.shape[0]
        kvh, grp, dh = self.kv_heads, self.group, self.head_dim

        x = self.norm(h)
        q = self.q_proj(x).view(n_nodes, kvh, grp, dh)
        k_all, v_all = self.kv_proj(x).view(n_nodes, 2, kvh, dh).unbind(1)
        values = v_all[neighbours]  # [N, k, kvh, dh]

        rel = self.rel(offsets)  # [N, k, rel_hidden]
        bias = self.rel_bias(rel).permute(0, 2, 1)
        scores = torch.einsum("nhgd,njhd->nhgj", q, k_all[neighbours])
        scores = scores / math.sqrt(dh) + bias.reshape(n_nodes, kvh, grp, -1)
        scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))

        weights = scores.softmax(dim=-1)
        weights = F.dropout(weights, p=self.dropout, training=self.training)
        # `rel_value` is linear, so sum_j w_j (v_j + W r_j + b) =
        # sum_j w_j v_j + W (sum_j w_j r_j) + b sum_j w_j.
        out = torch.einsum("nhgj,njhd->nhgd", weights, values)
        agg = torch.einsum("nhgj,njr->nhgr", weights, rel)
        w_rel = self.rel_value.weight.view(kvh, dh, -1)
        b_rel = self.rel_value.bias.view(1, kvh, 1, dh)
        out = out + torch.einsum("nhgr,hdr->nhgd", agg, w_rel)
        out = out + weights.sum(dim=-1, keepdim=True) * b_rel

        out = out.reshape(n_nodes, -1)
        if self.gate is not None:
            out = torch.sigmoid(self.gate(x)) * out
        h = h + self.drop(self.out_proj(out))
        return h + self.mlp(self.norm_mlp(h))  # `Mlp` applies the dropout



class FusedWriteBack(LightningModule):
    """Nodes attend to their event's latents and their neighbours at once.

    The write-back of a latent model (see arXiv:1810.00825, arXiv:2607.20214): 
    every node attends, in one softmax, to its event's latent tokens and (optionally)
    to its neighbours of a `NodePlan`, so global and sparse context are normalised
    against each other. Neighbour scores get a per-head relative-geometry
    bias. Followed by an optional low-rank
    sigmoid output gate, a residual connection, an optional node MLP and a
    final `LayerNorm`.
    """

    def __init__(
        self,
        latent_dim: int,
        pulse_dim: int,
        num_heads: int,
        kv_heads: int,
        dropout: float,
        mlp_ratio: int,
        output_gate: bool,
        gate_rank: int,
        neighbours: bool,
        n_coords: int = 4,
        rel_hidden: int = 16,
        mlp_type: str = "gelu",
    ) -> None:
        """Construct `FusedWriteBack` (`neighbours=False`: latents only)."""
        super().__init__()
        self.kv_heads = kv_heads
        self.group = num_heads // kv_heads
        self.head_dim = pulse_dim // num_heads
        self.kv_dim = kv_heads * self.head_dim
        self.dropout = dropout

        self.norm_q = nn.LayerNorm(pulse_dim)
        self.q_proj = nn.Linear(pulse_dim, pulse_dim)
        self.norm_kv = nn.LayerNorm(latent_dim)
        self.kv_proj = nn.Linear(latent_dim, 2 * self.kv_dim)
        self.norm_nb: Optional[nn.LayerNorm] = None
        self.nb_kv_proj: Optional[nn.Linear] = None
        self.rel: Optional[nn.Sequential] = None
        self.rel_bias: Optional[nn.Linear] = None
        if neighbours:
            self.norm_nb = nn.LayerNorm(pulse_dim)
            self.nb_kv_proj = nn.Linear(pulse_dim, 2 * self.kv_dim)
            self.rel = nn.Sequential(
                nn.Linear(n_coords, rel_hidden), nn.GELU(approximate="tanh")
            )
            self.rel_bias = nn.Linear(rel_hidden, num_heads)
        self.gate = (
            low_rank_gate(pulse_dim, gate_rank) if output_gate else None
        )
        self.out_proj = nn.Linear(pulse_dim, pulse_dim)
        self.norm_out = nn.LayerNorm(pulse_dim)
        self.drop = nn.Dropout(dropout)
        self.norm_mlp: Optional[nn.LayerNorm] = None
        self.mlp: Optional[nn.Module] = None
        if mlp_ratio > 0:
            self.norm_mlp = nn.LayerNorm(pulse_dim)
            self.mlp = make_mlp(
                pulse_dim, mlp_ratio, mlp_type, _GELU_TANH, dropout
            )

    def forward(
        self,
        pulses: Tensor,
        latents: Tensor,
        layout: PaddedLayout,
        node_ctx: Optional[tuple],
        bias: Optional[Tensor] = None,
    ) -> Tensor:
        """Update pulses from their event's latents and their neighbours.

        Args:
            pulses: Pulse representations, `[N, P]`.
            latents: Latents of every event, `[B, Q, D]`.
            layout: Pulse layout of the batch.
            node_ctx: `(neighbours [N, k], valid [N, k], offsets [N, k, C])`
                (a `NodePlan`), or `None` for latents only.
            bias: Optional per-head bias on the latent scores,
                `[B, H, n_slots, Q]` (space-time bias).

        Returns:
            Updated pulses, `[N, P]`.
        """
        kvh, grp, dh = self.kv_heads, self.group, self.head_dim
        n_events, n_q = latents.shape[0], latents.shape[1]
        n_nodes, n_slots = pulses.shape[0], layout.n_slots

        lkv = self.kv_proj(self.norm_kv(latents))
        lat_k, lat_v = lkv.view(n_events, n_q, 2, kvh, dh).unbind(2)

        x = self.norm_q(pulses)
        q = self.q_proj(x)  # [N, P]
        q_dense = layout.to_dense(q).view(n_events, n_slots, kvh, grp, dh)
        s_lat = torch.einsum("bshgd,bqhd->bshgq", q_dense, lat_k)
        s_lat = s_lat / math.sqrt(dh)
        if bias is not None:  # [B, H, S, Q] -> [B, S, kvh, grp, Q]
            per_head = bias.to(s_lat.dtype).permute(0, 2, 1, 3)
            s_lat = s_lat + per_head.reshape(n_events, n_slots, kvh, grp, n_q)
        s_lat = layout.to_flat(s_lat.reshape(n_events, n_slots, -1))
        scores = s_lat.view(n_nodes, kvh, grp, n_q)

        nb_v: Optional[Tensor] = None
        if node_ctx is not None:
            assert self.nb_kv_proj is not None and self.norm_nb is not None
            assert self.rel is not None and self.rel_bias is not None
            neighbours, valid, offsets = node_ctx
            n_nbr = neighbours.shape[1]
            nkv = self.nb_kv_proj(self.norm_nb(pulses))[neighbours]
            nb_k, nb_v = nkv.view(n_nodes, n_nbr, 2, kvh, dh).unbind(2)
            s_nb = torch.einsum(
                "nhgd,njhd->nhgj", q.view(n_nodes, kvh, grp, dh), nb_k
            ) / math.sqrt(dh)
            rel = self.rel_bias(self.rel(offsets)).permute(0, 2, 1)
            s_nb = s_nb + rel.reshape(n_nodes, kvh, grp, n_nbr)
            s_nb = s_nb.masked_fill(~valid[:, None, None, :], float("-inf"))
            scores = torch.cat([scores, s_nb], dim=-1)

        weights = scores.softmax(dim=-1)
        weights = F.dropout(weights, p=self.dropout, training=self.training)

        w_lat = layout.to_dense(weights[..., :n_q].reshape(n_nodes, -1))
        w_lat = w_lat.view(n_events, n_slots, kvh, grp, n_q)
        out = torch.einsum("bshgq,bqhd->bshgd", w_lat, lat_v)
        out = layout.to_flat(out.reshape(n_events, n_slots, -1))  # [N, P]
        if nb_v is not None:
            out_nb = torch.einsum("nhgj,njhd->nhgd", weights[..., n_q:], nb_v)
            out = out + out_nb.reshape(n_nodes, -1)
        if self.gate is not None:
            out = torch.sigmoid(self.gate(x)) * out
        pulses = pulses + self.drop(self.out_proj(out))
        if self.mlp is not None:
            assert self.norm_mlp is not None
            pulses = pulses + self.mlp(self.norm_mlp(pulses))
        return self.norm_out(pulses)


class NeighbourPlanner(LightningModule):
    """Neighbours of the nodes of each event.

    For every node: its `k` nearest nodes of the same event in space-time
    (x, y, z and `time_weight` times t, in input units), and their offsets.

    The distance search is chunked (`chunk` query rows at a time) and its
    matrix product runs in full float32, also with TF32 enabled.
    """

    def __init__(
        self,
        position_columns: Sequence[int] = (0, 1, 2),
        time_column: int = 3,
        time_weight: float = 1.0,
        k: int = 16,
        chunk: int = 256,
    ) -> None:
        """Construct `NeighbourPlanner`.

        Args:
            position_columns: Columns of `x` holding x, y, z.
            time_column: Column of `x` holding t.
            time_weight: Weight of t against x, y, z in the distance (e.g.
                metres of light travel per time unit over metres per
                position unit).
            k: Neighbours per node, including the node itself.
            chunk: Query rows per distance chunk (memory against speed).
        """
        super().__init__()
        columns = [int(c) for c in position_columns] + [int(time_column)]
        if len(columns) != 4 or len(set(columns)) != 4:
            raise ValueError("Need 3 distinct position columns and a time.")
        if k < 1 or chunk < 1 or time_weight <= 0:
            raise ValueError("Need `k >= 1`, `chunk >= 1`, `time_weight > 0`.")
        self.k = k
        self.chunk = chunk
        self.register_buffer(
            "coordinate_index",
            torch.tensor(columns, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "coordinate_scale",
            torch.tensor([1.0, 1.0, 1.0, float(time_weight)]),
            persistent=False,
        )

    @torch.no_grad()
    def select_neighbours(
        self, pos: Tensor, layout: PaddedLayout
    ) -> Tuple[Tensor, Tensor]:
        """The `k` nearest nodes in space-time of every node, per event.

        Returns:
            Flat neighbour indices `[N, k]` (missing ones point at the node
            itself) and a boolean `[N, k]` mask of real neighbours.
        """
        n_slots = layout.n_slots
        k = min(self.k, n_slots)
        dense = layout.to_dense(pos.float())  # [B, S, 4]
        real = layout.valid()

        idx_parts, ok_parts = [], []
        for start in range(0, n_slots, self.chunk):
            stop = start + self.chunk
            dist = _pairwise_distances(dense[:, start:stop], dense)
            if real is not None:
                dist = dist.masked_fill(~real[:, None, :], float("inf"))
            dist, idx = _stable_topk(dist, k, largest=False)
            idx_parts.append(idx)
            ok_parts.append(torch.isfinite(dist))
        idx = torch.cat(idx_parts, dim=1)  # [B, S, k], slot within event
        flat = layout.to_flat(idx + layout.starts[:, None, None])
        valid = layout.to_flat(torch.cat(ok_parts, dim=1))
        own = torch.arange(flat.shape[0], device=flat.device)[:, None]
        return torch.where(valid, flat, own), valid

    def forward(  # type: ignore[override]
        self, x: Tensor, layout: PaddedLayout
    ) -> NodePlan:
        """Neighbour plan of every node.

        Args:
            x: Input node features, `[N, F]`; the coordinate columns give
                the geometry.
            layout: `PaddedLayout` of the batch.

        Returns:
            The `NodePlan`.
        """
        pos = x.index_select(1, self.coordinate_index)
        pos = pos * self.coordinate_scale.to(x.dtype)
        neighbours, valid = self.select_neighbours(pos, layout)
        offsets = pos[neighbours] - pos[:, None, :]  # [N, k, 4]
        return NodePlan(neighbours, valid, offsets)
