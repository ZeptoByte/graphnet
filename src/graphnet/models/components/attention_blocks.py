"""Attention and transformer blocks used in graphnet models."""

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.functional import Tensor
from torch.nn.functional import linear, scaled_dot_product_attention
from pytorch_lightning import LightningModule


class DropPath(LightningModule):
    """Drop paths (Stochastic Depth) per sample."""

    def __init__(
        self,
        drop_prob: float = 0.0,
    ):
        """Construct `DropPath`.

        Args:
            drop_prob: Probability of dropping a path during training.
                If 0.0, no paths are dropped. Defaults to None.
        """
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass."""
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)
        return x * random_tensor

    def extra_repr(self) -> str:
        """Return extra representation of the module."""
        return "p={}".format(self.drop_prob)


class Mlp(LightningModule):
    """Multi-Layer Perceptron (MLP) module."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        activation: nn.Module = nn.GELU,
        dropout_prob: float = 0.0,
        hidden_dropout_prob: float = 0.0,
    ):
        """Construct `Mlp`.

        Args:
            in_features: Number of input features.
            hidden_features: Number of hidden features. Defaults to None.
                If None, it is set to the value of `in_features`.
            out_features: Number of output features. Defaults to None.
                If None, it is set to the value of `in_features`.
            activation: Activation layer. Defaults to `nn.GELU`.
            dropout_prob: Dropout probability on the output. Defaults to 0.0.
            hidden_dropout_prob: Dropout probability on the hidden layer,
                after the activation. Defaults to 0.0.
        """
        super().__init__()
        if in_features <= 0:
            raise ValueError(
                f"in_features must be greater than 0, got in_features "
                f"{in_features} instead"
            )
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.input_projection = nn.Linear(in_features, hidden_features)
        self.activation = activation()
        self.hidden_dropout = (
            nn.Dropout(hidden_dropout_prob)
            if hidden_dropout_prob > 0.0
            else nn.Identity()
        )
        self.output_projection = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass."""
        x = self.input_projection(x)
        x = self.activation(x)
        x = self.hidden_dropout(x)
        x = self.output_projection(x)
        x = self.dropout(x)
        return x


class SwiGLUMlp(LightningModule):
    """Gated feed-forward network with a SiLU gate (SwiGLU).

    `out(x) = W_out (silu(x W_gate) * (x W_value))`, as in Shazeer (2020),
    "GLU Variants Improve Transformer". The gate and value projections are
    one fused `nn.Linear` to `2 * hidden_features`.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: Optional[int] = None,
        dropout_prob: float = 0.0,
        hidden_dropout_prob: float = 0.0,
    ):
        """Construct `SwiGLUMlp`.

        Args:
            in_features: Number of input features.
            hidden_features: Width of the gated hidden layer (each of the
                gate and value projections).
            out_features: Number of output features. Defaults to
                `in_features`.
            dropout_prob: Dropout probability on the output.
            hidden_dropout_prob: Dropout probability on the gated hidden
                layer. Defaults to 0.0.
        """
        super().__init__()
        if in_features <= 0 or hidden_features <= 0:
            raise ValueError(
                f"in_features and hidden_features must be positive, got "
                f"{in_features} and {hidden_features}"
            )
        out_features = out_features or in_features
        self.input_projection = nn.Linear(in_features, 2 * hidden_features)
        self.hidden_dropout = (
            nn.Dropout(hidden_dropout_prob)
            if hidden_dropout_prob > 0.0
            else nn.Identity()
        )
        self.output_projection = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass."""
        gate, value = self.input_projection(x).chunk(2, dim=-1)
        hidden = self.hidden_dropout(nn.functional.silu(gate) * value)
        return self.dropout(self.output_projection(hidden))


MLP_TYPES = ("gelu", "swiglu")


def make_mlp(
    input_dim: int,
    mlp_ratio: float,
    mlp_type: str,
    activation: nn.Module,
    dropout: float,
    hidden_dropout: float = 0.0,
) -> LightningModule:
    """Feed-forward network of a transformer block.

    `mlp_type` "gelu": `Mlp` with hidden width `mlp_ratio * input_dim`;
    "swiglu": `SwiGLUMlp` with hidden width `2/3 * mlp_ratio * input_dim`
    (rounded up to a multiple of 8), so that it has about the same number
    of parameters and FLOPs as the "gelu" network (`activation` unused).
    `dropout` acts on the output, `hidden_dropout` on the hidden layer.
    """
    if mlp_type not in MLP_TYPES:
        raise ValueError(
            f"mlp_type must be one of {MLP_TYPES}, got {mlp_type}"
        )
    if mlp_type == "swiglu":
        hidden = int(2 * input_dim * mlp_ratio / 3)
        hidden = 8 * ((hidden + 7) // 8)
        return SwiGLUMlp(
            input_dim,
            hidden,
            dropout_prob=dropout,
            hidden_dropout_prob=hidden_dropout,
        )
    return Mlp(
        in_features=input_dim,
        hidden_features=int(input_dim * mlp_ratio),
        activation=activation,
        dropout_prob=dropout,
        hidden_dropout_prob=hidden_dropout,
    )


class Attention_rel(LightningModule):
    """Attention mechanism with relative position bias."""

    def __init__(
        self,
        input_dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        attn_head_dim: Optional[int] = None,
    ):
        """Construct 'Attention_rel'.

        Args:
            input_dim: Dimension of the input tensor.
            num_heads: the number of attention heads to use (default: 8)
            qkv_bias: whether to add bias to the query, key, and value
                projections. Defaults to False.
            qk_scale: a scaling factor that multiplies the dot product of query
                and key vectors. Defaults to None. If None, computed as
                :math: `head_dim^(-1/2)`.
            attn_drop: the dropout probability for the attention weights.
                Defaults to 0.0.
            proj_drop: the dropout probability for the output of the attention
                module. Defaults to 0.0.
            attn_head_dim: the feature dimensionality of each attention head.
                Defaults to None. If None, computed as `dim // num_heads`.
        """
        if input_dim <= 0 or num_heads <= 0:
            raise ValueError(
                f"dim and num_heads must be greater than 0,"
                f" got input_dim={input_dim} and num_heads={num_heads} instead"
            )

        super().__init__()
        self.num_heads = num_heads
        head_dim = attn_head_dim or input_dim // num_heads
        all_head_dim = head_dim * self.num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.proj_q = nn.Linear(input_dim, all_head_dim, bias=False)
        self.proj_k = nn.Linear(input_dim, all_head_dim, bias=False)
        self.proj_v = nn.Linear(input_dim, all_head_dim, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(all_head_dim))
            self.v_bias = nn.Parameter(torch.zeros(all_head_dim))
        else:
            self.q_bias = None
            self.v_bias = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(all_head_dim, input_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        rel_pos_bias: Optional[
            Union[Tensor, Tuple[Tensor, Tensor, Tensor]]
        ] = None,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass.

        `rel_pos_bias` is either the relative encoding `[B, L, L, C]`
        (`C` the head dimension, shared by the heads), or its affine
        factors `(d, w, b)` from `SpacetimeEncoder.affine_factors` with
        encoding `d[..., None] * w + b`: the same attention without
        building the `[B, L, L, C]` tensor, since
        `sum_c q_c (d w_c + b_c) = d (q.w) + q.b` and
        `sum_j a_ij (d_ij w + b) = (sum_j a_ij d_ij) w + (sum_j a_ij) b`.
        The factors can also hold `K` basis functions of the pair, `phi` of
        shape `[B, K, L, L]` and `w` of shape `[K, C]`, for the encoding
        `sum_k phi_k[..., None] * w_k + b` (factored term by term).
        """
        batch_size, event_length, _ = q.shape

        q = linear(input=q, weight=self.proj_q.weight, bias=self.q_bias)
        q = q.reshape(batch_size, event_length, self.num_heads, -1).permute(
            0, 2, 1, 3
        )
        k = linear(input=k, weight=self.proj_k.weight, bias=None)
        k = k.reshape(batch_size, k.shape[1], self.num_heads, -1).permute(
            0, 2, 1, 3
        )
        v = linear(input=v, weight=self.proj_v.weight, bias=self.v_bias)
        v = v.reshape(batch_size, v.shape[1], self.num_heads, -1).permute(
            0, 2, 1, 3
        )

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        factored = isinstance(rel_pos_bias, tuple)
        if factored:
            distance, rel_weight, rel_bias = rel_pos_bias  # type: ignore
            basis = distance.dim() == 4  # [B, K, L, L] with weights [K, C]
            q_b = q @ rel_bias.to(q.dtype)
            if basis:
                q_w = q @ rel_weight.t().to(q.dtype)  # [B, H, L, K]
                for k in range(distance.shape[1]):
                    attn = attn + distance[:, k : k + 1].to(attn.dtype) * q_w[
                        ..., k
                    ].unsqueeze(-1)
                attn = attn + q_b.unsqueeze(-1)
            else:
                distance = distance.unsqueeze(1)  # [B, 1, L, L]
                q_w = q @ rel_weight.to(q.dtype)  # [B, H, L]
                attn = attn + (
                    distance.to(attn.dtype) * q_w.unsqueeze(-1)
                    + q_b.unsqueeze(-1)
                )
        elif rel_pos_bias is not None:
            bias = torch.einsum("bhic,bijc->bhij", q, rel_pos_bias)
            attn = attn + bias
        if key_padding_mask is not None:
            assert (
                key_padding_mask.dtype == torch.float32
                or key_padding_mask.dtype == torch.float16
            ), "incorrect mask dtype"
            bias = torch.min(
                key_padding_mask[:, None, :], key_padding_mask[:, :, None]
            )
            bias[
                torch.max(
                    key_padding_mask[:, None, :], key_padding_mask[:, :, None]
                )
                < 0
            ] = 0
            attn = attn + bias.unsqueeze(1)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2)
        if factored:
            # row sums of the (dropped-out) attention, not assumed to be 1
            row_sum = attn.sum(-1)
            if basis:
                weighted_basis = torch.stack(
                    [
                        (attn * distance[:, k : k + 1].to(attn.dtype)).sum(-1)
                        for k in range(distance.shape[1])
                    ],
                    -1,
                )  # [B, H, L, K]
                rel = weighted_basis @ rel_weight.to(
                    attn.dtype
                ) + row_sum.unsqueeze(-1) * rel_bias.to(attn.dtype)
            else:
                weighted_distance = (attn * distance.to(attn.dtype)).sum(-1)
                rel = weighted_distance.unsqueeze(-1) * rel_weight.to(
                    attn.dtype
                ) + row_sum.unsqueeze(-1) * rel_bias.to(attn.dtype)
            x = x + rel.transpose(1, 2).to(x.dtype)
        elif rel_pos_bias is not None:
            x = x + torch.einsum("bhij,bijc->bihc", attn, rel_pos_bias)
        x = x.reshape(batch_size, event_length, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block_rel(LightningModule):
    """Implementation of BEiTv2 Block."""

    def __init__(
        self,
        input_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        dropout: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        init_values: Optional[float] = None,
        activation: nn.Module = nn.GELU,
        norm_layer: nn.Module = nn.LayerNorm,
        attn_head_dim: Optional[int] = None,
        mlp_type: str = "gelu",
    ):
        """Construct 'Block_rel'.

        Args:
            input_dim: Dimension of the input tensor.
            num_heads: Number of attention heads to use in the `Attention_rel`
            layer.
            mlp_ratio: Ratio of the hidden size of the feedforward network to
                the input size in the `Mlp` layer.
            qkv_bias: Whether or not to include bias terms in the query, key,
                and value matrices in the `Attention_rel` layer.
            qk_scale: Scaling factor for the dot product of the query and key
                matrices in the `Attention_rel` layer.
            dropout: Dropout probability to use in the `Mlp` layer.
            attn_drop: Dropout probability to use in the `Attention_rel` layer.
            drop_path: Probability of applying drop path regularization to the
                output of the layer.
            init_values: Initial value to use for the `gamma_1` and `gamma_2`
                parameters if not `None`.
            activation: Activation function to use in the `Mlp` layer.
            norm_layer: Normalization layer to use.
            attn_head_dim: Dimension of the attention head outputs in the
                `Attention_rel` layer.
            mlp_type: Feed-forward network, "gelu" (`Mlp`, default) or
                "swiglu" (`SwiGLUMlp` at about the same size, see
                `make_mlp`).
        """
        super().__init__()
        self.norm1 = norm_layer(input_dim)
        self.attn = Attention_rel(
            input_dim,
            num_heads,
            attn_drop=attn_drop,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_head_dim=attn_head_dim,
        )
        self.drop_path = (
            DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        )
        self.norm2 = norm_layer(input_dim)
        self.mlp = make_mlp(
            input_dim, mlp_ratio, mlp_type, activation, dropout
        )

        if init_values is not None:
            self.gamma_1 = nn.Parameter(
                init_values * torch.ones(input_dim), requires_grad=True
            )
            self.gamma_2 = nn.Parameter(
                init_values * torch.ones(input_dim), requires_grad=True
            )
        else:
            self.gamma_1, self.gamma_2 = None, None

    def forward(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        rel_pos_bias: Optional[
            Union[Tensor, Tuple[Tensor, Tensor, Tensor]]
        ] = None,
        kv: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass."""
        if self.gamma_1 is None:
            xn = self.norm1(x)
            kv = xn if kv is None else self.norm1(kv)
            x = x + self.drop_path(
                self.attn(
                    xn,
                    kv,
                    kv,
                    rel_pos_bias=rel_pos_bias,
                    key_padding_mask=key_padding_mask,
                )
            )
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        else:
            xn = self.norm1(x)
            kv = xn if kv is None else self.norm1(kv)
            x = x + self.drop_path(
                self.gamma_1
                * self.drop_path(
                    self.attn(
                        xn,
                        kv,
                        kv,
                        rel_pos_bias=rel_pos_bias,
                        key_padding_mask=key_padding_mask,
                    )
                )
            )
            x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class QKNormAttention(nn.Module):
    """Multi-head attention with normalized queries and keys.

    As `nn.MultiheadAttention` (batch first), except that the query and key
    of every head are scaled to unit length before their dot product, and
    the result is multiplied by a learned temperature per head:
    `logit = tau_h * cos(q, k)`. The size of the attention logits is then
    bounded by `tau_h`, instead of growing with the norms of the
    projection weights (attention-logit growth, Dehghani et al. 2023,
    arXiv:2302.05442; Wortsman et al. 2023, arXiv:2309.14322). The
    temperatures are parametrized by their logarithm.

    The parameter names are those of `nn.MultiheadAttention`
    (`in_proj_weight`, `in_proj_bias`, `out_proj`), so its weights load
    directly; only `log_temperature` is new. Unlike there, the key bias is
    not redundant: the keys are normalized after it is added.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        temperature: Optional[float] = None,
    ):
        """Construct `QKNormAttention`.

        Args:
            embed_dim: Dimension of the input and output.
            num_heads: Number of attention heads.
            dropout: Dropout probability on the attention weights.
            temperature: Initial temperature of every head. Defaults to
                `sqrt(head_dim)`, the logit scale of the unnormalized
                attention for queries and keys with unit-variance entries.
        """
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads "
                f"({num_heads})."
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.in_proj_weight = nn.Parameter(
            torch.empty(3 * embed_dim, embed_dim)
        )
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)
        if temperature is None:
            temperature = self.head_dim**0.5
        self.log_temperature = nn.Parameter(
            torch.full((num_heads,), float(temperature)).log()
        )

    def _project(
        self, query: Tensor, key: Tensor, value: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Return the heads of q, k, v, each `[B, num_heads, L, head_dim]`."""
        if query is key and key is value:
            q, k, v = linear(
                query, self.in_proj_weight, self.in_proj_bias
            ).chunk(3, dim=-1)
        else:
            w_q, w_k, w_v = self.in_proj_weight.chunk(3)
            b_q, b_k, b_v = self.in_proj_bias.chunk(3)
            q = linear(query, w_q, b_q)
            k = linear(key, w_k, b_k)
            v = linear(value, w_v, b_v)

        def heads(x: Tensor) -> Tensor:
            return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(
                1, 2
            )

        return heads(q), heads(k), heads(v)

    def _normalize(self, q: Tensor, k: Tensor) -> Tuple[Tensor, Tensor]:
        """Scale queries and keys to unit length, the queries by `tau_h`.

        In float32, so that the normalization is exact under autocast.
        """
        tau = self.log_temperature.float().exp()[:, None, None]
        q32, k32 = q.float(), k.float()
        q = tau * q32 / q32.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        k = k32 / k32.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return q, k

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[Tensor, None]:
        """Forward pass, with the masks of `nn.MultiheadAttention`.

        Args:
            query: `[B, L, embed_dim]`.
            key: `[B, S, embed_dim]`.
            value: `[B, S, embed_dim]`.
            attn_mask: `[L, S]` or `[B * num_heads, L, S]`; boolean (True:
                not attended) or additive float.
            key_padding_mask: `[B, S]`; boolean (True: padding) or additive
                float.
            need_weights: Must be False (the weights are not returned).

        Returns:
            The output `[B, L, embed_dim]` and None (in place of the
            attention weights of `nn.MultiheadAttention`).
        """
        assert not need_weights, "QKNormAttention does not return weights."
        batch_size, length, _ = query.shape
        q, k, v = self._project(query, key, value)
        q, k = self._normalize(q, k)
        q, k = q.to(v.dtype), k.to(v.dtype)

        mask = None
        if attn_mask is not None:
            mask = _additive_mask(attn_mask, v.dtype)
            if mask.dim() == 3:
                mask = mask.view(batch_size, self.num_heads, *mask.shape[1:])
        if key_padding_mask is not None:
            padding = _additive_mask(key_padding_mask, v.dtype)
            padding = padding[:, None, None, :]
            mask = padding if mask is None else mask + padding

        # the temperature is already in the queries: no 1 / sqrt(head_dim)
        x = scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            scale=1.0,
        )
        x = x.transpose(1, 2).reshape(batch_size, length, self.embed_dim)
        return self.out_proj(x), None


def _additive_mask(mask: Tensor, dtype: torch.dtype) -> Tensor:
    """Return `mask` as an additive float mask (boolean True -> -inf)."""
    if mask.dtype == torch.bool:
        additive = torch.zeros(mask.shape, dtype=dtype, device=mask.device)
        return additive.masked_fill(mask, -torch.inf)
    return mask.to(dtype)


class Block(LightningModule):
    """Transformer block."""

    def __init__(
        self,
        input_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        init_values: Optional[float] = None,
        activation: nn.Module = nn.GELU,
        norm_layer: nn.Module = nn.LayerNorm,
        qk_norm: bool = False,
        mlp_type: str = "gelu",
        proj_drop: float = 0.0,
        mlp_hidden_drop: float = 0.0,
    ):
        """Construct 'Block'.

        Args:
            input_dim: Dimension of the input tensor.
            num_heads: Number of attention heads to use in the
                `MultiheadAttention` layer.
            mlp_ratio: Ratio of the hidden size of the feedforward network to
                the input size in the `Mlp` layer.
            dropout: Dropout probability to use in the `Mlp` layer.
            attn_drop: Dropout probability to use in the `MultiheadAttention`
                layer.
            drop_path: Probability of applying drop path regularization to the
                output of the layer.
            init_values: Initial value to use for the `gamma_1` and `gamma_2`
                parameters if not `None`.
            activation: Activation function to use in the `Mlp` layer.
            norm_layer: Normalization layer to use.
            qk_norm: If True, use `QKNormAttention` (normalized queries and
                keys, learned temperature per head) instead of
                `nn.MultiheadAttention`. Same parameter names, plus
                `attn.log_temperature`.
            mlp_type: Feed-forward network, "gelu" (`Mlp`, default) or
                "swiglu" (`SwiGLUMlp` at about the same size, see
                `make_mlp`).
            proj_drop: Dropout probability on the attention output, before
                the residual connection. Defaults to 0.0.
            mlp_hidden_drop: Dropout probability on the hidden layer of the
                `Mlp`. Defaults to 0.0. With `attn_drop`, `proj_drop`,
                `mlp_hidden_drop` and `dropout` all equal to `p`, the block
                has the dropout of a pre-norm `nn.TransformerEncoderLayer`
                with `dropout=p`.
        """
        super().__init__()
        self.norm1 = norm_layer(input_dim)
        if qk_norm:
            self.attn = QKNormAttention(
                input_dim, num_heads, dropout=attn_drop
            )
        else:
            self.attn = nn.MultiheadAttention(
                input_dim, num_heads, dropout=attn_drop, batch_first=True
            )
        self.proj_drop = (
            nn.Dropout(proj_drop) if proj_drop > 0.0 else nn.Identity()
        )
        self.drop_path = (
            DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        )
        self.norm2 = norm_layer(input_dim)
        self.mlp = make_mlp(
            input_dim,
            mlp_ratio,
            mlp_type,
            activation,
            dropout,
            hidden_dropout=mlp_hidden_drop,
        )

        if init_values is not None:
            self.gamma_1 = nn.Parameter(
                init_values * torch.ones((input_dim)), requires_grad=True
            )
            self.gamma_2 = nn.Parameter(
                init_values * torch.ones((input_dim)), requires_grad=True
            )
        else:
            self.gamma_1, self.gamma_2 = None, None

    def forward(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass."""
        if self.gamma_1 is None:
            xn = self.norm1(x)
            x = x + self.drop_path(
                self.proj_drop(
                    self.attn(
                        xn,
                        xn,
                        xn,
                        attn_mask=attn_mask,
                        key_padding_mask=key_padding_mask,
                        need_weights=False,
                    )[0]
                )
            )
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        else:
            xn = self.norm1(x)
            x = x + self.drop_path(
                self.gamma_1
                * self.proj_drop(
                    self.attn(
                        xn,
                        xn,
                        xn,
                        attn_mask=attn_mask,
                        key_padding_mask=key_padding_mask,
                        need_weights=False,
                    )[0]
                )
            )
            x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class LatentAnchorBias(LightningModule):
    """Attention bias between learned queries and points in space-time.

    For attention between `Q` (Latents) and `S` (Sensors). Positions are 
    centred per event and expressed in metres and nanoseconds. 
    Each query has an anchor `a` (space in units of `axis_scale` metres, 
    time in units of `axis_scale / speed` ns, i.e. in light-travel distance), 
    learned likethe query anchors of Anchor DETR (see arXiv:2109.07107). With
    `v = speed * exp(log_speed)`, a propagation speed (e.g. muon velocity or 
    light speed in the medium) times a learned correction:

        d = sqrt(|x - a_xyz|^2 + 1),   r = v * (t - a_t) - d

    Head `h` of bias `i` adds `w[i] . (log1p(d / L), asinh(r / L),
    |asinh(r / L)|)` to the attention scores, `L = length_scale`, as an
    additive geometric bias in the manner of relative position attention
    (see arXiv:1803.02155). The light-cone residual is related to the
    signed space-time interval of the IceMix solution (see
    arXiv:2310.15674, `SpacetimeEncoder`), but `d` and `r` are kept apart
    and the pairs are query-point rather than point-point.

    Optionally the anchors follow the queries' state: `base +
    anchor_shift(state)`, with the shift bounded by `max_shift` anchor
    units. The weights start small and random, the shift at zero.
    """

    def __init__(
        self,
        n_queries: int,
        num_heads: int,
        query_dim: int,
        *,
        axis_scale: float,
        time_scale: float,
        speed: float,
        length_scale: float,
        n_biases: int = 1,
        max_shift: float = 1.0,
        weight_std: float = 0.02,
    ) -> None:
        """Construct `LatentAnchorBias`.

        Args:
            n_queries: Number of queries `Q`, each with its own anchor.
            num_heads: Attention heads `H`; each gets its own weights.
            query_dim: Width of the query states read by `anchor_shift`.
            axis_scale: Metres per input position unit; also the anchors'
                unit of space.
            time_scale: Nanoseconds per input time unit.
            speed: Propagation speed in metres per nanosecond (e.g. about
                0.3 for muon in ice); sets the anchors' unit of time.
            length_scale: Length `L` in metres of the feature transforms.
            n_biases: Number of separately weighted biases (one per
                attention that uses the features).
            max_shift: Bound of the anchor shift, in anchor units.
            weight_std: Standard deviation of the initial weights.
        """
        super().__init__()
        if min(axis_scale, time_scale, speed, length_scale) <= 0:
            raise ValueError("Scales, speed and length must be positive.")
        if n_queries < 1 or num_heads < 1 or n_biases < 1:
            raise ValueError("Need at least one query, head and bias.")
        self.speed = float(speed)
        self.length_scale = float(length_scale)
        self.max_shift = float(max_shift)
        self.anchors = nn.Parameter(0.5 * torch.randn(n_queries, 4))
        self.log_speed = nn.Parameter(torch.zeros(()))  # correction to speed
        self.weights = nn.Parameter(
            weight_std * torch.randn(n_biases, 3, num_heads)
        )
        # Anchor shift from the query state. The output layer starts at
        # zero, so the anchors start state-independent.
        self.shift_norm = nn.LayerNorm(query_dim)
        self.shift_proj = nn.Linear(query_dim, 4)
        nn.init.zeros_(self.shift_proj.weight)
        nn.init.zeros_(self.shift_proj.bias)
        # Input units -> (m, m, m, ns); anchor units -> (m, m, m, ns).
        self.register_buffer(
            "unit",
            torch.tensor([axis_scale] * 3 + [time_scale]),
            persistent=False,
        )
        self.register_buffer(
            "anchor_unit",
            torch.tensor([axis_scale] * 3 + [axis_scale / speed]),
            persistent=False,
        )

    def anchor_shift(self, states: Tensor) -> Tensor:
        """Anchor shift `[B, Q, 4]` in anchor units, bounded by `max_shift`.

        Args:
            states: Query states, `[B, Q, query_dim]`, ordered like the
                anchors.
        """
        shift = self.shift_proj(self.shift_norm(states))
        return self.max_shift * torch.tanh(shift)

    def centred(self, pos: Tensor, valid: Optional[Tensor]) -> Tensor:
        """Event-centred coordinates `[B, S, 4]` in (m, m, m, ns).

        Args:
            pos: Point coordinates (x, y, z, t) in input units, `[B, S, 4]`,
                zero in padding slots.
            valid: Boolean `[B, S]` mask of real points, or `None`.
        """
        pos = pos.float() * self.unit
        if valid is None:
            return pos - pos.mean(1, keepdim=True)
        weight = valid.unsqueeze(-1).to(pos.dtype)
        count = weight.sum(1, keepdim=True).clamp_min(1.0)
        centre = (pos * weight).sum(1, keepdim=True) / count
        return (pos - centre) * weight  # zero on padding

    def features(self, rel: Tensor, shift: Optional[Tensor] = None) -> Tensor:
        """Geometric features `[B, Q, S, 3]` of centred positions.

        Args:
            rel: Output of `centred`, `[B, S, 4]`.
            shift: Optional anchor shift in anchor units, `[B, Q, 4]`.
        """
        anchors = self.anchors.float()[None]  # [1, Q, 4]
        if shift is not None:
            anchors = anchors + shift.float()
        anchors = anchors * self.anchor_unit
        delta = rel.unsqueeze(1) - anchors.unsqueeze(2)  # [B, Q, S, 4]
        # +1 m^2 keeps the gradient of the distance finite at the anchor.
        dist = delta[..., :3].pow(2).sum(-1).add(1.0).sqrt()
        speed = self.speed * self.log_speed.exp()
        resid = torch.asinh((delta[..., 3] * speed - dist) / self.length_scale)
        return torch.stack(
            [torch.log1p(dist / self.length_scale), resid, resid.abs()],
            dim=-1,
        )

    def bias(
        self,
        phi: Tensor,
        index: int = 0,
        padding_mask: Optional[Tensor] = None,
        transpose: bool = False,
    ) -> Tensor:
        """Per-head attention bias from `features`.

        Args:
            phi: Output of `features`, `[B, Q, S, 3]`.
            index: Which of the `n_biases` weight sets to use.
            padding_mask: Optional boolean `[B, S]`, True for padding
                points; their bias is `-inf` (only when the points are the
                keys, `transpose=False`).
            transpose: False: queries attend to points, `[B, H, Q, S]`.
                True: points attend to queries, `[B, H, S, Q]`.

        Returns:
            The additive bias, ready for `scaled_dot_product_attention`.
        """
        if transpose:
            return torch.einsum("bqsf,fh->bhsq", phi, self.weights[index])
        bias = torch.einsum("bqsf,fh->bhqs", phi, self.weights[index])
        if padding_mask is not None:
            bias = bias.masked_fill(
                padding_mask[:, None, None, :], float("-inf")
            )
        return bias


def _fold_heads(q: Tensor, kv_heads: int, group: int, head_dim: int) -> Tensor:
    """`[B, Nq, kvh*grp*dh]` -> `[B, kvh, grp*Nq, dh]` (grouped-query fold).

    The query heads that share a key/value head are stacked along the query
    axis, so plain attention serves all of them without copying keys or
    values. Faster than `scaled_dot_product_attention(enable_gqa=True)`
    (torch 2.7), which falls back to a slower kernel with an attention mask
    (measured 3-20x on GPU, 2-4x on CPU, at the model's sizes).
    """
    n_b, n_q, _ = q.shape
    q = q.view(n_b, n_q, kv_heads, group, head_dim).permute(0, 2, 3, 1, 4)
    return q.reshape(n_b, kv_heads, group * n_q, head_dim)


def _unfold_heads(
    attn: Tensor, n_q: int, kv_heads: int, group: int, head_dim: int
) -> Tensor:
    """Inverse of `_fold_heads`: `[B, kvh, grp*Nq, dh]` -> `[B, Nq, P]`."""
    n_b = attn.shape[0]
    attn = attn.view(n_b, kv_heads, group, n_q, head_dim)
    return attn.permute(0, 3, 1, 2, 4).reshape(n_b, n_q, -1)


class LatentCrossAttention(LightningModule):
    """Latent tokens (width D) read pulse keys/values (width P).
    
    Perceiver-Style (arXiv:2103.03206) cross-attention with learned latents

    Like `nn.MultiheadAttention` cross-attention (see arXiv:1706.03762),
    with learned latents as queries (see arXiv:1810.00825), grouped-query
    heads, a pre-norm residual and a learned null key/value slot that lets
    a latent attend to nothing (see arXiv:2309.17453).

    Owns the pulse K/V projection (`kv_heads` heads). Queries are projected
    `D -> P` and split into `num_heads` heads that share the K/V heads; the
    result is projected back to `D` and added to the latents. Every event
    is assumed to have at least one pulse.
    """

    def __init__(
        self,
        latent_dim: int,
        pulse_dim: int,
        num_heads: int,
        kv_heads: int,
        dropout: float,
    ) -> None:
        """Construct `LatentCrossAttention`."""
        super().__init__()
        self.kv_heads = kv_heads
        self.group = num_heads // kv_heads
        self.head_dim = pulse_dim // num_heads
        self.kv_dim = kv_heads * self.head_dim
        self.dropout = dropout

        self.norm_q = nn.LayerNorm(latent_dim)
        self.q_proj = nn.Linear(latent_dim, pulse_dim)
        self.out_proj = nn.Linear(pulse_dim, latent_dim)
        self.drop = nn.Dropout(dropout)
        self.kv_proj = nn.Linear(pulse_dim, 2 * self.kv_dim)
        self.null_kv = nn.Parameter(torch.empty(2 * self.kv_dim))
        nn.init.normal_(self.null_kv, std=0.02)

    def kv(
        self,
        points: Tensor,
        n_events: int,
        length: int,
        slot_index: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Project points to padded keys/values `[B, kvh, L, dh]`.

        Slot 0 of every event holds the learned null key/value; the points
        fill the following slots, padding slots also hold the null slot
        (mask them in `read`).

        Args:
            points: Point features of all events, `[N, P]`, events
                contiguous.
            n_events: Number of events `B`.
            length: Key slots per event `L`, including the null slot.
            slot_index: Row of every point in the `[B * L]` slots, or
                `None` if every event has `L - 1` points (a reshape then
                suffices).
        """
        kv = self.kv_proj(points)  # [N, 2 * kv_dim]
        null = self.null_kv.to(kv.dtype)
        if slot_index is None:
            kv = kv.view(n_events, length - 1, 2 * self.kv_dim)
            dense = torch.cat([null.expand(n_events, 1, -1), kv], dim=1)
        else:
            dense = null.expand(n_events * length, -1).clone(
                memory_format=torch.contiguous_format
            )
            dense.index_copy_(0, slot_index, kv)
        dense = dense.view(n_events, length, 2, self.kv_heads, self.head_dim)
        dense = dense.permute(2, 0, 3, 1, 4)  # [2, B, kvh, L, dh]
        return dense[0], dense[1]

    def read(
        self,
        latents: Tensor,
        k: Tensor,
        v: Tensor,
        mask: Optional[Tensor],
        n_events: int,
        bias: Optional[Tensor] = None,
    ) -> Tensor:
        """Cross-attend latents to the pulses.

        Args:
            latents: Learned latents shared by all events, `[Q, D]`, or
                per-event latents `[B, Q, D]`.
            k: Keys, `[B, kv_heads, L, head_dim]`.
            v: Values, `[B, kv_heads, L, head_dim]`.
            mask: Boolean key mask `[B, L]` (True = attend), or `None`.
            n_events: Number of events `B`.
            bias: Optional additive per-head bias `[B, H, Q, L]` that already
                contains `-inf` for padded keys (replaces `mask`).

        Returns:
            Updated latents, `[B, Q, D]`.
        """
        kvh, grp, dh = self.kv_heads, self.group, self.head_dim
        shared = latents.dim() == 2
        q = self.q_proj(self.norm_q(latents)) # pre-norm: LayerNorm only feeds the query projection
        n_q = q.shape[-2]
        if shared:  # event-independent: fold once, broadcast over events
            q = _fold_heads(q.unsqueeze(0), kvh, grp, dh)
            q = q.expand(n_events, -1, -1, -1)
        else:
            q = _fold_heads(q, kvh, grp, dh)

        attn_mask: Optional[Tensor] = None
        if bias is not None:
            attn_mask = bias.to(q.dtype).reshape(n_events, kvh, grp * n_q, -1)
        elif mask is not None:
            attn_mask = mask[:, None, None, :]
        attn = scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = self.drop(self.out_proj(_unfold_heads(attn, n_q, kvh, grp, dh)))
        return (latents.unsqueeze(0) if shared else latents) + out # residual


class LatentAttentionPool(LightningModule):
    """Pool a set of tokens `[B, M, D]` into `[B, D]` with learned weights.

    The `D` channels are split into `num_heads` heads; each head scores
    every token against a learned query (after a `LayerNorm`) and averages
    the tokens with the softmax of the scores. The query starts at zero, so
    the pool starts as exact mean pooling. 

    Optional per-token weights in `[0, 1]` fade tokens in (`0` removes a token exactly).
    -> Intended to support task schedules which isolate specific latents to single tasks,
    including both g (auxuliary gate) and h (cross-task gate) in `MultiTaskBundleRejection`.
    """

    def __init__(self, dim: int, num_heads: int) -> None:
        """Construct `LatentAttentionPool`.

        Args:
            dim: Token width `D`.
            num_heads: Number of heads (must divide `D`).
        """
        super().__init__()
        if num_heads < 1 or dim % num_heads != 0:
            raise ValueError("`num_heads` must divide `dim`.")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Parameter(torch.zeros(dim))

    def forward(self, z: Tensor, weights: Optional[Tensor] = None) -> Tensor:
        """Pool `z` `[B, M, D]` into `[B, D]` (optional weights `[M]`)."""
        n_b, n_m, dim = z.shape
        heads, head_dim = self.num_heads, self.head_dim
        keys = self.norm(z).view(n_b, n_m, heads, head_dim)
        query = self.query.view(1, 1, heads, head_dim).to(keys.dtype)
        scores = (keys * query).sum(-1) / math.sqrt(head_dim)  # [B, M, H]
        if weights is not None:  # log(0) = -inf removes a token exactly
            scores = scores + torch.log(weights.to(scores.dtype))[:, None]
        attn = scores.softmax(dim=1).unsqueeze(-1)
        pooled = (z.reshape(n_b, n_m, heads, head_dim) * attn).sum(1)
        return pooled.reshape(n_b, dim)
