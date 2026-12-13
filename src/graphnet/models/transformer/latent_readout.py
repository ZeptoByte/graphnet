"""Task readout heads over a model's latent tokens.

For latent models (e.g. Perceiver-style, arXiv:2103.03206), 
`MultiTaskBundleRejection`): each task turns latent tokens `[B, S, D]` into 
its own output vector with a `ReadoutHead` (a pooling module, a linear layer and a GELU).
 Pooling: `"flatten"` (concatenate the latents), `"lowrank"` (project each latent to
`readout_rank` numbers, then concatenate) or `"attention"` (learned
per-head softmax weights over the latents, starting as mean pooling,
`LatentAttentionPool`). `LatentReadout` holds one head per task; a task
reads a subset of the latents (its rows) or all of them, optionally with a
per-task attention summary of every latent added before the activation.

    readout = LatentReadout(D, out_dim, task_rows=[[0, 1, 2], None], n_latents=S)
    out = readout(latents)  # [B, n_tasks * out_dim]
"""

import math
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torch import Tensor

from graphnet.models.components.attention_blocks import LatentAttentionPool

READOUTS = ("flatten", "lowrank", "attention")


class FlattenPool(LightningModule):
    """Concatenate latents `[B, M, D]` into `[B, M * D]`."""

    def forward(self, z: Tensor, weights: Optional[Tensor] = None) -> Tensor:
        """Flatten `z`, scaling each latent by its fade-in weight."""
        if weights is not None:
            z = z * weights[None, :, None]
        return z.flatten(1)


class LowRankFlatten(LightningModule):
    """Project each latent `D -> rank`, then flatten to `[B, M * rank]`."""

    def __init__(self, dim: int, rank: int) -> None:
        """Construct `LowRankFlatten`."""
        super().__init__()
        self.down = nn.Linear(dim, rank)

    def forward(self, z: Tensor, weights: Optional[Tensor] = None) -> Tensor:
        """Project and flatten `z` `[B, M, D]`."""
        low = self.down(z)
        if weights is not None:
            low = low * weights[None, :, None]
        return low.flatten(1)


class ReadoutHead(LightningModule):
    """Pooling module, linear layer and GELU for `n_in` latents."""

    def __init__(
        self,
        n_in: int,
        latent_dim: int,
        out_dim: int,
        readout: str = "flatten",
        pool_heads: int = 4,
        readout_rank: int = 16,
    ) -> None:
        """Construct `ReadoutHead`.

        Args:
            n_in: Number of latents the head reads.
            latent_dim: Latent width `D`.
            out_dim: Output width.
            readout: `"flatten"`, `"lowrank"` or `"attention"`.
            pool_heads: Heads of the attention pool (must divide `D`).
            readout_rank: Numbers kept per latent for `"lowrank"`.
        """
        super().__init__()
        if readout not in READOUTS:
            raise ValueError(f"`readout` must be one of {READOUTS}.")
        if readout_rank < 1:
            raise ValueError("`readout_rank` must be at least 1.")
        self.pool: nn.Module
        if readout == "flatten":
            self.pool, width = FlattenPool(), n_in * latent_dim
        elif readout == "attention":
            self.pool = LatentAttentionPool(latent_dim, pool_heads)
            width = latent_dim
        else:
            self.pool = LowRankFlatten(latent_dim, readout_rank)
            width = n_in * readout_rank
        self.linear = nn.Linear(width, out_dim)
        self.act = nn.GELU(approximate="tanh")

    def forward(
        self,
        z: Tensor,
        weights: Optional[Tensor] = None,
        extra: Optional[Tensor] = None,
    ) -> Tensor:
        """Read latents `z` `[B, M, D]` out into `[B, out_dim]`.

        Args:
            z: Latents.
            weights: Optional fade-in weights `[M]` in `[0, 1]` (`0`
                removes a latent's influence exactly, `1` is a normal
                latent).
            extra: Optional `[B, out_dim]` added before the GELU.
        """
        pre = self.linear(self.pool(z, weights))
        return self.act(pre if extra is None else pre + extra)


class LatentReadout(LightningModule):
    """One `ReadoutHead` per task over a model's latent tokens.

    Task `t` reads the latents `task_rows[t]` (in that order), or every
    latent for `None`. With `summaries`, each task also gets an attention
    summary of every latent, projected and added before its head's GELU.
    In evaluation mode, tasks outside `active` are not computed; their
    output chunks are filled with `fill`.

    When every task reads every latent with attention pooling and no
    summaries, all heads run at once: every head normalises the same
    latents, so the `LayerNorm` statistics are computed once and each
    head's scale and shift fold into its pool query,
    `((x_hat g + b) . q) = x_hat . (g q) + b . q` (the same result).
    """

    def __init__(
        self,
        latent_dim: int,
        out_dim: int,
        task_rows: Sequence[Optional[Sequence[int]]],
        n_latents: int,
        readout: str = "flatten",
        pool_heads: int = 4,
        readout_rank: int = 16,
        summaries: bool = False,
    ) -> None:
        """Construct `LatentReadout`.

        Args:
            latent_dim: Latent width `D`.
            out_dim: Output width per task.
            task_rows: For each task, the latent rows it reads, or `None`
                for every latent.
            n_latents: Number of latents `S` of the model.
            readout: `"flatten"`, `"lowrank"` or `"attention"`.
            pool_heads: Heads of the attention pools (must divide `D`).
            readout_rank: Numbers kept per latent for `"lowrank"`.
            summaries: Add a per-task attention summary of every latent.
        """
        super().__init__()
        if len(task_rows) < 1:
            raise ValueError("Need at least one task.")
        for rows in task_rows:
            if rows is not None and not (
                len(rows) > 0 and all(0 <= r < n_latents for r in rows)
            ):
                raise ValueError(f"Task rows must be in [0, {n_latents}).")
        self.readout = readout
        self.out_dim = out_dim
        self.n_latents = n_latents
        self.reads_all = [rows is None for rows in task_rows]
        self.n_inputs = [
            n_latents if rows is None else len(rows) for rows in task_rows
        ]
        for task, rows in enumerate(task_rows):
            if rows is not None:
                self.register_buffer(
                    f"rows_{task}",
                    torch.tensor(list(rows), dtype=torch.long),
                    persistent=False,
                )
        self.heads = nn.ModuleList(
            [
                ReadoutHead(
                    n_in,
                    latent_dim,
                    out_dim,
                    readout,
                    pool_heads,
                    readout_rank,
                )
                for n_in in self.n_inputs
            ]
        )
        self.summaries: Optional[nn.ModuleList] = None
        if summaries:
            self.summaries = nn.ModuleList(
                [
                    nn.Sequential(
                        LatentAttentionPool(latent_dim, pool_heads),
                        nn.Linear(latent_dim, out_dim, bias=False),
                    )
                    for _ in task_rows
                ]
            )

    def forward(  # type: ignore[override]
        self,
        latents: Tensor,
        weights: Optional[List[Optional[Tensor]]] = None,
        summary_weights: Optional[Tensor] = None,
    ) -> Tensor:
        """Read the latents out, one chunk per task.

        Args:
            latents: Latents, `[B, S, D]`.
            weights: Optional per-task fade-in weights over the latents
                each task reads (`[n_inputs[t]]` or `None` per task).
            summary_weights: Optional fade-in weights `[T, S]` of the
                summaries.

        Returns:
            `[B, T * out_dim]`, task `t` in columns
            `t * out_dim:(t + 1) * out_dim`.
        """
        n_tasks = len(self.heads)
        batched = (
            self.summaries is None
            and self.readout == "attention"
            and all(self.reads_all)
            and (weights is None or all(w is not None for w in weights))
        )
        if batched:
            stacked = None if weights is None else torch.stack(weights)
            return self._all_attention_heads(latents, stacked)

        def run(task: int) -> Tensor:
            extra = None
            if self.summaries is not None:
                pool, proj = self.summaries[task]
                sw = None if summary_weights is None else summary_weights[task]
                extra = proj(pool(latents, sw))
            z = latents
            if not self.reads_all[task]:
                z = latents.index_select(1, getattr(self, f"rows_{task}"))
            w = None if weights is None else weights[task]
            return self.heads[task](z, w, extra)

        return torch.cat([run(task) for task in range(n_tasks)], dim=1)

    def _all_attention_heads(
        self, z: Tensor, weights: Optional[Tensor]
    ) -> Tensor:
        """All attention heads at once over every latent (see the class).

        Args:
            z: Latents `[B, M, D]`.
            weights: Optional fade-in weights `[T, M]`.
        """
        n_b, n_m, dim = z.shape
        pools = [head.pool for head in self.heads]
        linears = [head.linear for head in self.heads]
        n_t = len(pools)
        heads, head_dim = pools[0].num_heads, pools[0].head_dim
        gamma = torch.stack([p.norm.weight for p in pools])  # [T, D]
        beta = torch.stack([p.norm.bias for p in pools])
        query = torch.stack([p.query for p in pools])
        x_hat = F.layer_norm(z, (dim,), eps=pools[0].norm.eps)
        x_hat = x_hat.view(n_b, n_m, heads, head_dim)
        g_q = (gamma * query).view(n_t, heads, head_dim).to(x_hat.dtype)
        b_q = (beta * query).view(n_t, heads, head_dim).sum(-1)  # [T, H]
        scores = torch.einsum("bmhd,thd->btmh", x_hat, g_q)
        scores = scores + b_q.to(scores.dtype)[None, :, None, :]
        scores = scores / math.sqrt(head_dim)
        if weights is not None:
            scores = (
                scores + torch.log(weights.to(scores.dtype))[None, ..., None]
            )
        attn = scores.softmax(dim=2)  # over the latents
        pooled = torch.einsum(
            "btmh,bmhd->bthd", attn, z.reshape(n_b, n_m, heads, head_dim)
        ).reshape(n_b, n_t, dim)
        w_lin = torch.stack([lin.weight for lin in linears])  # [T, out, D]
        b_lin = torch.stack([lin.bias for lin in linears])
        pre = torch.einsum("btd,tod->bto", pooled, w_lin.to(pooled.dtype))
        out = F.gelu(pre + b_lin.to(pre.dtype), approximate="tanh")
        return out.reshape(n_b, -1)
