import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """
    RMS(x) = sqrt(mean_j(x_j^2) + eps)

    RMSNorm(x) = w ⊙ x / RMS(x)
    """

    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        rms = torch.sqrt(
            x.pow(2).mean(dim=-1, keepdim=True)
            + self.eps
        )
        return self.weight * (x / rms)


class RotaryEmbedding(nn.Module):
    """
    RoPE rotates pairs of query/key features according to
    token position. Values are not rotated.
    """

    def __init__(
        self,
        d_head,
        max_sequence_length,
        base=10000.0,
    ):
        super().__init__()

        if d_head % 2 != 0:
            raise ValueError(
                "RoPE requires an even head dimension."
            )

        inverse_frequency = 1.0 / (
            base
            ** (
                torch.arange(0, d_head, 2).float()
                / d_head
            )
        )

        positions = torch.arange(
            max_sequence_length
        ).float()

        angles = torch.outer(
            positions,
            inverse_frequency,
        )

        self.register_buffer(
            "cosine",
            angles.cos(),
            persistent=False,
        )
        self.register_buffer(
            "sine",
            angles.sin(),
            persistent=False,
        )

    def forward(self, x):
        # x: [B, heads, T, d_head]
        sequence_length = x.size(-2)

        cosine = self.cosine[
            :sequence_length
        ][None, None, :, :]

        sine = self.sine[
            :sequence_length
        ][None, None, :, :]

        even = x[..., 0::2]
        odd = x[..., 1::2]

        rotated_even = even * cosine - odd * sine
        rotated_odd = even * sine + odd * cosine

        return torch.stack(
            [rotated_even, rotated_odd],
            dim=-1,
        ).flatten(start_dim=-2)


class CausalSelfAttention(nn.Module):
    """
    Q = XW_Q
    K = XW_K
    V = XW_V

    S = RoPE(Q) RoPE(K)^T / sqrt(d_head) + M
    Pi = softmax(S)
    A = Concat(Pi V) W_O
    """

    def __init__(self, config):
        super().__init__()

        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_head = (
            config.d_model // config.n_heads
        )

        self.query = nn.Linear(
            config.d_model,
            config.d_model,
            bias=False,
        )
        self.key = nn.Linear(
            config.d_model,
            config.d_model,
            bias=False,
        )
        self.value = nn.Linear(
            config.d_model,
            config.d_model,
            bias=False,
        )
        self.output = nn.Linear(
            config.d_model,
            config.d_model,
            bias=False,
        )

        self.rope = RotaryEmbedding(
            self.d_head,
            config.context_length,
        )

        self.attention_dropout = nn.Dropout(
            config.dropout
        )
        self.output_dropout = nn.Dropout(
            config.dropout
        )

        causal_mask = torch.tril(
            torch.ones(
                config.context_length,
                config.context_length,
                dtype=torch.bool,
            )
        )

        self.register_buffer(
            "causal_mask",
            causal_mask[None, None, :, :],
            persistent=False,
        )

    def split_heads(self, x):
        batch_size, sequence_length, _ = x.shape

        x = x.view(
            batch_size,
            sequence_length,
            self.n_heads,
            self.d_head,
        )

        return x.transpose(1, 2)

    def merge_heads(self, x):
        batch_size, _, sequence_length, _ = x.shape

        x = x.transpose(1, 2).contiguous()

        return x.view(
            batch_size,
            sequence_length,
            self.d_model,
        )

    def forward(
        self,
        x,
        return_attention=False,
    ):
        sequence_length = x.size(1)

        if sequence_length > self.causal_mask.size(-1):
            raise ValueError(
                "Input exceeds configured context length."
            )

        query = self.split_heads(self.query(x))
        key = self.split_heads(self.key(x))
        value = self.split_heads(self.value(x))

        query = self.rope(query)
        key = self.rope(key)

        scores = torch.matmul(
            query,
            key.transpose(-2, -1),
        ) / math.sqrt(self.d_head)

        mask = self.causal_mask[
            :, :, :sequence_length, :sequence_length
        ]

        scores = scores.masked_fill(
            ~mask,
            torch.finfo(scores.dtype).min,
        )

        probabilities = F.softmax(
            scores,
            dim=-1,
        )

        probabilities = self.attention_dropout(
            probabilities
        )

        head_output = torch.matmul(
            probabilities,
            value,
        )

        output = self.output(
            self.merge_heads(head_output)
        )

        output = self.output_dropout(output)

        if return_attention:
            return output, probabilities

        return output


class SwiGLU(nn.Module):
    """
    Z1 = XW1 + b1
    Z2 = XW2 + b2

    Y = [SiLU(Z1) ⊙ Z2]W3 + b3
    """

    def __init__(
        self,
        d_in,
        d_hidden,
        d_out,
        dropout=0.0,
    ):
        super().__init__()

        self.linear_1 = nn.Linear(
            d_in,
            d_hidden,
        )
        self.linear_2 = nn.Linear(
            d_in,
            d_hidden,
        )
        self.output = nn.Linear(
            d_hidden,
            d_out,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        hidden = (
            F.silu(self.linear_1(x))
            * self.linear_2(x)
        )

        return self.dropout(
            self.output(hidden)
        )
