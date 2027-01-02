"""FT — foundation-model manager for RAFA's embedding mode.

Self-contained rewrite of the Anlu s38000 reference-conditioned architecture
(arXiv:2610.06180) inside this file. The upstream implementation
(TheDatumOrg/TSB-AD ``TSB_AD/models/anlu/``) was used ONLY as a reference:
no upstream files are vendored, imported, or pushed — everything below is
written here, in FT's own structure.

What FT provides:

* :func:`load_foundation_model` — simple loader for the published s38000
  weights (Hugging Face ``thu-sail-lab/Anlu`` ``model.safetensors``): resolves
  a local path / ``ANLU_CHECKPOINT`` env var / automatic HF download on first
  use, verifies the release SHA256, and loads with ``strict=True`` into the
  rewrite below (parameter names preserved, so the published checkpoint fits).
* :class:`FT` — the manager RAFA's ``embeddings`` mode instantiates. RAFA
  only calls ``FT(model_name, X, pool=...)`` and ``ft.embed(Z)``; FT owns everything
  else. The constructor takes the full series and each model initializes
  itself from it (``_init_<model_name>`` — for ``"anlu"``: reference prefix
  + full-series stats + cached reference memory, precomputed with the
  model's own forward path), and the single public entry point ``embed(Z)``
  dispatches on ``model_name`` to that model's implementation
  (``_embed_<model_name>``), running query windows through the query half of
  the forward with the cached memory and outputting the model's last hidden
  layer (``query_local_embeddings``, ``(B, T, C, d_proj)``). Pooling is
  configurable: ``mean`` averages each window (the default), while ``flatten``
  preserves all hidden values instead of averaging them. Layers: ``local`` (256-d),
  ``anomaly`` (128-d pre-logit), ``encoder`` (512-d).

RAFA uses ``FT.embed`` as the VectorDB ``embedding_fn``; VectorDB applies it
at BOTH ingest and query time, so stored vectors and queries live in the
same embedding space and all distances are measured there.

The published model is univariate; multi-channel input is embedded per channel
and concatenated (documented extension). Flattened multivariate ``(M, d*W)``
windows are disambiguated with the channel count learned from the series at
construction.
"""

from __future__ import annotations

import hashlib
import math
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_REPO = "thu-sail-lab/Anlu"
WEIGHTS_FILE = "model.safetensors"
WEIGHTS_SHA256 = "aad7c29293665fc9c6dbed7db2798cf9d1986ba4fc53694d1bd2c7e9f90388d8"


# --------------------------------------------------------------------------- #
# architecture (rewritten in this file; parameter names match the s38000       #
# checkpoint so the published weights load with strict=True)                   #
# --------------------------------------------------------------------------- #
class _RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-5):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        normed = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(normed + self.eps)
        return (self.scale * x.type_as(self.scale)).type_as(x)


class _ResidualSiLUMLP(nn.Module):
    """Two-layer SiLU MLP with a residual projection (patch projections)."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim if hidden_dim is not None else in_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, out_dim, bias=True)
        self.res_proj = (nn.Identity() if in_dim == out_dim
                         else nn.Linear(in_dim, out_dim, bias=True))

    def forward(self, x):
        return self.res_proj(x) + self.fc2(F.silu(self.fc1(x)))


class _RotaryEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device, dtype):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        return torch.einsum("i,j->ij", t, self.inv_freq).to(dtype=dtype)


def _apply_rope(x, freqs):
    b, s, d = x.shape
    pairs = x.view(b, s, d // 2, 2)
    cos = freqs[:s].cos().unsqueeze(0)
    sin = freqs[:s].sin().unsqueeze(0)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack([y0, y1], dim=-1).reshape(b, s, d)


class _PerDimScale(nn.Module):
    """Learned per-dimension query scaling."""

    def __init__(self, num_heads: int, head_dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(num_heads, head_dim))

    def forward(self, q):
        return q * self.scale.unsqueeze(0).unsqueeze(0)


class _FactorizedAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, attn_scale: str = "dim",
                 use_rope: bool = True):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attn_scale = attn_scale
        self.use_rope = use_rope
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.per_dim_scale = _PerDimScale(num_heads, self.head_dim)
        self.rope = _RotaryEmbedding(self.head_dim) if use_rope else None

    def _scale(self) -> float:
        return 1.0 / float(self.head_dim) if self.attn_scale == "dim" \
            else 1.0 / math.sqrt(float(self.head_dim))

    def forward(self, x, attn_mask=None, rope_freqs=None):
        b, s, _ = x.shape
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        if self.use_rope and rope_freqs is not None:
            q = _apply_rope(q, rope_freqs)
            k = _apply_rope(k, rope_freqs)
        q = q.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.per_dim_scale(q.transpose(1, 2)).transpose(1, 2)
        sdpa_mask = attn_mask.unsqueeze(1) if attn_mask is not None else None
        query_has_keys = None
        if sdpa_mask is not None:
            # Fully masked query rows would NaN in cuDNN SDPA backward: give
            # them one dummy key, then zero their output again.
            query_has_keys = sdpa_mask.any(dim=-1, keepdim=True)
            dummy_key = torch.arange(k.shape[-2], device=k.device) == 0
            sdpa_mask = sdpa_mask | (~query_has_keys & dummy_key)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=sdpa_mask, dropout_p=0.0,
            is_causal=False, scale=self._scale())
        if query_has_keys is not None:
            y = y.masked_fill(~query_has_keys, 0.0)
        y = y.transpose(1, 2).contiguous().view(b, s, -1)
        return self.out_proj(y)


class _GLUFeedForward(nn.Module):
    """Bias-free gated SiLU feed-forward block."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class _EncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, attn_scale: str,
                 use_rope: bool, dropout: float, residual_attn_ratio: float,
                 residual_mlp_ratio: float, mix_mode: str = "attention"):
        super().__init__()
        if mix_mode not in {"attention", "mean"}:
            raise ValueError(f"Unsupported mix_mode: {mix_mode}")
        self.mix_mode = mix_mode
        self.residual_attn_ratio = residual_attn_ratio
        self.residual_mlp_ratio = residual_mlp_ratio
        self.norm1 = _RMSNorm(d_model)
        self.attn = _FactorizedAttention(d_model, num_heads, attn_scale, use_rope)
        if mix_mode == "mean":
            for name, param in self.attn.named_parameters():
                if "v_proj" not in name and "out_proj" not in name:
                    param.requires_grad = False
        self.norm2 = _RMSNorm(d_model)
        self.mlp = _GLUFeedForward(d_model, d_ff, dropout)

    @staticmethod
    def _mean_mix(x, attn_mask):
        if attn_mask is None:
            return x.mean(dim=1, keepdim=True).expand_as(x)
        valid = attn_mask.diagonal(dim1=-2, dim2=-1).to(dtype=x.dtype)
        denom = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        weights = (valid / denom).unsqueeze(-1)
        return (x * weights).sum(dim=1, keepdim=True).expand_as(x)

    def _mean_mix_v_out(self, x, attn_mask):
        # Match C>1 attention with uniform softmax: out(mean(V)).
        mixed_v = self._mean_mix(self.attn.v_proj(x), attn_mask)
        return self.attn.out_proj(mixed_v)

    def forward(self, x, attn_mask=None, rope_freqs=None):
        residual = x
        x = self.norm1(x)
        if self.mix_mode == "mean":
            x = self._mean_mix_v_out(x, attn_mask)
        else:
            x = self.attn(x, attn_mask=attn_mask, rope_freqs=rope_freqs)
        x = residual + self.residual_attn_ratio * x
        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        return residual + self.residual_mlp_ratio * x


class _FactorizedEncoder(nn.Module):
    """Factorized time/variate encoder. Internal layout (B, C, S, D);
    output layout (B, T, C, d_proj)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.d_model = config.d_model
        self.d_proj = config.d_proj
        self.num_layers = config.num_layers
        self.use_rope = config.use_rope
        self.variate_layer_indices = set(config.variate_layer_indices or [])

        proj_hidden = config.proj_hidden_dim or config.d_model
        self.input_projection = _ResidualSiLUMLP(
            2 * config.patch_size, config.d_model, hidden_dim=proj_hidden)
        self.output_projection = _ResidualSiLUMLP(
            config.d_model, config.patch_size * config.d_proj, hidden_dim=proj_hidden)

        variate_mix = getattr(config, "variate_mix", "mean")
        self.layers = nn.ModuleList([
            _EncoderBlock(
                d_model=config.d_model, num_heads=config.num_heads,
                d_ff=config.d_ff, attn_scale=config.attn_scale, use_rope=True,
                dropout=config.d_ff_dropout,
                residual_attn_ratio=config.residual_attn_ratio,
                residual_mlp_ratio=config.residual_mlp_ratio,
                mix_mode=("mean" if (i in self.variate_layer_indices
                                     and variate_mix == "mean") else "attention"),
            )
            for i in range(config.num_layers)
        ])
        if self.use_rope:
            self.rope_embedder = _RotaryEmbedding(config.d_model)

    # -- patching ---------------------------------------------------------- #
    def _patchify(self, time_series, attention_mask, missing_channel):
        b, seq_len, c = time_series.shape
        p = self.patch_size
        padded = math.ceil(seq_len / p) * p
        if padded > seq_len:
            pad = padded - seq_len
            time_series = F.pad(time_series, (0, 0, 0, pad), value=0.0)
            attention_mask = F.pad(attention_mask, (0, pad), value=False)
            missing_channel = F.pad(missing_channel, (0, 0, 0, pad), value=1.0)
        num_patches = padded // p
        values = time_series.view(b, num_patches, p, c).permute(0, 3, 1, 2).contiguous()
        missing = missing_channel.view(b, num_patches, p, c).permute(0, 3, 1, 2).contiguous()
        patches = torch.cat([values, missing], dim=-1)
        patch_mask = attention_mask.view(b, num_patches, p).any(dim=-1)
        return patches, patch_mask, seq_len

    def _build_time_mask(self, patch_mask, num_channels):
        b, num_patches = patch_mask.shape
        valid = patch_mask.unsqueeze(1).expand(-1, num_channels, -1).reshape(
            b * num_channels, num_patches)
        return valid.unsqueeze(-1) & valid.unsqueeze(-2)

    def _build_variate_mask(self, patch_mask, num_channels):
        b, num_patches = patch_mask.shape
        valid = patch_mask.unsqueeze(-1).expand(-1, -1, num_channels).reshape(
            b * num_patches, num_channels)
        return valid.unsqueeze(-1) & valid.unsqueeze(-2)

    def forward(self, time_series, mask, masked_positions=None):
        if time_series.dim() == 2:
            time_series = time_series.unsqueeze(-1)
        mask = mask.bool()
        if masked_positions is None:
            masked_positions = torch.zeros_like(mask)
        elif masked_positions.dtype != torch.bool:
            masked_positions = masked_positions.bool()
        b, _, c = time_series.shape
        missing = ((~mask) | masked_positions).to(time_series.dtype).unsqueeze(-1)
        missing = missing.expand(-1, -1, c)
        patches, patch_mask, seq_len = self._patchify(time_series, mask, missing)
        num_patches = patches.shape[2]
        hidden = self.input_projection(patches)          # (B, C, S, D)
        rope_freqs = None
        if self.use_rope:
            rope_freqs = self.rope_embedder(num_patches, device=hidden.device,
                                            dtype=hidden.dtype)
        for layer_idx, layer in enumerate(self.layers):
            if layer_idx in self.variate_layer_indices:
                hv = hidden.permute(0, 2, 1, 3).contiguous()
                flat = hv.reshape(b * num_patches, c, self.d_model)
                flat = layer(flat, attn_mask=self._build_variate_mask(patch_mask, c),
                             rope_freqs=None)
                hidden = flat.view(b, num_patches, c, self.d_model)
                hidden = hidden.permute(0, 2, 1, 3).contiguous()
            else:
                flat = hidden.reshape(b * c, num_patches, self.d_model)
                flat = layer(flat, attn_mask=self._build_time_mask(patch_mask, c),
                             rope_freqs=rope_freqs)
                hidden = flat.view(b, c, num_patches, self.d_model)
        projected = self.output_projection(hidden)
        patch_proj = projected.view(b, c, num_patches, self.patch_size, self.d_proj)
        patch_proj = patch_proj.permute(0, 2, 3, 1, 4).contiguous()
        return patch_proj.view(b, -1, c, self.d_proj)[:, :seq_len, :, :]


class _PerceiverResampler(nn.Module):
    """Perceiver resampler: latent memory tokens attend to [reference + latents]."""

    def __init__(self, d_proj: int, num_heads: int, num_memory_tokens: int,
                 num_layers: int, dropout: float, norm_type: str = "rmsnorm"):
        super().__init__()
        if norm_type not in {"layernorm", "rmsnorm"}:
            raise ValueError("norm_type must be 'layernorm' or 'rmsnorm'")
        norm_cls = _RMSNorm if norm_type == "rmsnorm" else nn.LayerNorm
        self.memory_queries = nn.Parameter(
            torch.randn(1, num_memory_tokens, d_proj) * 0.02)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "query_norm": norm_cls(d_proj),
                "kv_norm": norm_cls(d_proj),
                "cross_attn": nn.MultiheadAttention(
                    embed_dim=d_proj, num_heads=num_heads,
                    dropout=dropout, batch_first=True),
                "ffn_norm": norm_cls(d_proj),
                "ffn": nn.Sequential(
                    nn.Linear(d_proj, d_proj * 4), nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(d_proj * 4, d_proj)),
            })
            for _ in range(max(1, num_layers))
        ])
        self.final_norm = norm_cls(d_proj)

    def forward(self, reference_tokens, reference_mask,
                return_attention_weights: bool = False):
        b = reference_tokens.size(0)
        memory = self.memory_queries.expand(b, -1, -1)
        reference_mask = reference_mask.bool()
        memory_mask = torch.ones(b, memory.size(1), dtype=torch.bool,
                                 device=reference_mask.device)
        weights = []
        for layer in self.layers:
            kv = torch.cat([reference_tokens, memory], dim=1)
            kv_mask = torch.cat([reference_mask, memory_mask], dim=1)
            kwargs = {"need_weights": return_attention_weights}
            if return_attention_weights:
                kwargs["average_attn_weights"] = False
            attended, w = layer["cross_attn"](
                query=layer["query_norm"](memory),
                key=layer["kv_norm"](kv), value=layer["kv_norm"](kv),
                key_padding_mask=~kv_mask, **kwargs)
            memory = memory + attended
            memory = memory + layer["ffn"](layer["ffn_norm"](memory))
            if return_attention_weights:
                weights.append(w)
        memory = self.final_norm(memory)
        return (memory, weights) if return_attention_weights else memory


def _parse_layer_indices(spec: str, num_layers: int):
    if spec.strip().lower() in {"all", "*"}:
        return tuple(range(num_layers))
    layers = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx < 0 or idx >= num_layers:
            raise ValueError(f"Layer index {idx} out of range for num_layers={num_layers}")
        layers.append(idx)
    if not layers:
        raise ValueError("layer spec must contain at least one index")
    return tuple(dict.fromkeys(layers))


class _ReferenceConditionedModel(nn.Module):
    """Reference-conditioned detector: two factorized encoders (query +
    reference), a shared Perceiver resampler, and zero-init gated adapters at
    the selected depths. Attribute names match the published s38000 checkpoint
    so its weights load with strict=True."""

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        enc = config.encoder
        self.selected_layers = _parse_layer_indices(config.flamingo_layers,
                                                    enc.num_layers)
        self.reference_last_layer = enc.num_layers - 1
        toto_config = self._build_encoder_config(enc)
        self.encoder1 = _FactorizedEncoder(toto_config)   # query encoder
        self.encoder2 = _FactorizedEncoder(toto_config)   # reference encoder
        self.memory_resampler = _PerceiverResampler(
            d_proj=enc.d_model, num_heads=enc.num_heads,
            num_memory_tokens=config.mgm_memory_tokens,
            num_layers=config.mgm_resampler_layers,
            dropout=config.dropout, norm_type="rmsnorm")
        self.query_norms = nn.ModuleList([_RMSNorm(enc.d_model) for _ in self.selected_layers])
        self.memory_norms = nn.ModuleList([_RMSNorm(enc.d_model) for _ in self.selected_layers])
        self.cross_attentions = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=enc.d_model, num_heads=enc.num_heads,
                                  dropout=config.dropout, batch_first=True)
            for _ in self.selected_layers
        ])
        self.adapter_output_projections = nn.ModuleList(
            [nn.Linear(enc.d_model, enc.d_model) for _ in self.selected_layers])
        self.adapter_ffn_norms = nn.ModuleList([_RMSNorm(enc.d_model) for _ in self.selected_layers])
        self.adapter_ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(enc.d_model, enc.d_model * 4), nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(enc.d_model * 4, enc.d_model))
            for _ in self.selected_layers
        ])
        self.anomaly_head = nn.Sequential(
            nn.Linear(enc.d_proj, enc.d_proj // 2), nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(enc.d_proj // 2, 2))
        self.query_reconstruction_head = nn.Sequential(
            nn.Linear(enc.d_proj, enc.d_proj * 4), nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(enc.d_proj * 4, enc.d_proj * 4), nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(enc.d_proj * 4, 1))
        self.attn_gate_alphas = nn.ParameterList(
            [nn.Parameter(torch.zeros(1)) for _ in self.selected_layers])
        self.ffn_gate_alphas = nn.ParameterList(
            [nn.Parameter(torch.zeros(1)) for _ in self.selected_layers])

    # -- config ------------------------------------------------------------ #
    @staticmethod
    def _build_encoder_config(enc):
        """Encoder config matching the published checkpoint (v4c50 TotoRCD)."""
        num_layers = enc.num_layers
        return SimpleNamespace(
            d_model=enc.d_model, d_proj=enc.d_proj, patch_size=enc.patch_size,
            num_layers=num_layers, num_heads=enc.num_heads,
            d_ff=getattr(enc, "d_ff", 2048), d_ff_dropout=0.0,
            use_rope=enc.use_rope,
            activation=getattr(enc, "activation", "gelu"),
            num_features=enc.num_features,
            variate_layer_indices=list(
                getattr(enc, "variate_layer_indices", None) or [num_layers - 1]),
            residual_attn_ratio=1.0, residual_mlp_ratio=1.0,
            attn_scale=getattr(enc, "attn_scale", "dim"),
            variate_mix=getattr(enc, "variate_mix", "mean"),
            proj_hidden_dim=None, init_mode="timercd")

    # -- shared pieces of the forward path ---------------------------------- #
    def _embed_patches(self, encoder, time_series, mask):
        if time_series.dim() == 2:
            time_series = time_series.unsqueeze(-1)
        mask = mask.bool()
        b, _, c = time_series.shape
        masked_positions = torch.zeros_like(mask)
        missing = ((~mask) | masked_positions).to(time_series.dtype).unsqueeze(-1)
        missing = missing.expand(-1, -1, c)
        patches, patch_mask, seq_len = encoder._patchify(time_series, mask, missing)
        hidden = encoder.input_projection(patches)
        return hidden, patch_mask, b, seq_len, c, hidden.size(2)

    def _apply_encoder_layer(self, encoder, hidden, patch_mask, layer_idx,
                             batch_size, num_channels, num_patches, rope_freqs):
        layer = encoder.layers[layer_idx]
        if layer_idx in encoder.variate_layer_indices:
            hv = hidden.permute(0, 2, 1, 3).contiguous()
            flat = hv.reshape(batch_size * num_patches, num_channels, encoder.d_model)
            flat = layer(flat, attn_mask=encoder._build_variate_mask(patch_mask, num_channels),
                         rope_freqs=None)
            hidden = flat.view(batch_size, num_patches, num_channels, encoder.d_model)
            return hidden.permute(0, 2, 1, 3).contiguous()
        flat = hidden.reshape(batch_size * num_channels, num_patches, encoder.d_model)
        flat = layer(flat, attn_mask=encoder._build_time_mask(patch_mask, num_channels),
                     rope_freqs=rope_freqs)
        return flat.view(batch_size, num_channels, num_patches, encoder.d_model)

    def _project_hidden_to_local(self, encoder, hidden, batch_size, seq_len,
                                 num_channels, num_patches):
        projected = encoder.output_projection(hidden)
        patch_proj = projected.view(batch_size, num_channels, num_patches,
                                    encoder.patch_size, encoder.d_proj)
        patch_proj = patch_proj.permute(0, 2, 3, 1, 4).contiguous()
        return patch_proj.view(batch_size, -1, num_channels, encoder.d_proj)[:, :seq_len, :, :]

    def _flatten_tokens(self, hidden, patch_mask, batch_size, num_channels, num_patches):
        tokens = hidden.reshape(batch_size, num_channels * num_patches, hidden.size(-1))
        token_mask = patch_mask.unsqueeze(1).expand(-1, num_channels, -1).reshape(
            batch_size, num_channels * num_patches)
        return tokens, token_mask

    def _adapter_axis(self, layer_idx: int) -> str:
        return "variate" if layer_idx in self.encoder1.variate_layer_indices else "time"

    def _resample_axis_memory(self, hidden, patch_mask, axis: str,
                              return_attention_weights: bool):
        b, c, p, width = hidden.shape
        memory_tokens = int(self.memory_resampler.memory_queries.size(1))
        if axis == "time":
            tokens = hidden.reshape(b * c, p, width)
            token_mask = patch_mask.unsqueeze(1).expand(-1, c, -1).reshape(b * c, p)
        elif axis == "variate":
            tokens = hidden.permute(0, 2, 1, 3).contiguous().reshape(b * p, c, width)
            token_mask = patch_mask.unsqueeze(-1).expand(-1, -1, c).reshape(b * p, c)
        else:
            raise ValueError(f"Unsupported adapter axis: {axis}")
        resampled = self.memory_resampler(
            tokens, token_mask, return_attention_weights=return_attention_weights)
        if return_attention_weights:
            mem, weights = resampled
        else:
            mem, weights = resampled, None
        if axis == "time":
            mem = mem.view(b, c, memory_tokens, width)
        else:
            mem = mem.view(b, p, memory_tokens, width)
        return mem, weights

    def _align_variate_memory(self, memory, target_patches: int):
        source_patches = int(memory.size(1))
        if source_patches == target_patches:
            return memory
        b, _, memory_tokens, width = memory.shape
        flat = memory.permute(0, 2, 3, 1).reshape(b, memory_tokens * width, source_patches)
        aligned = F.interpolate(flat, size=target_patches, mode="linear",
                                align_corners=False)
        return aligned.view(b, memory_tokens, width, target_patches).permute(0, 3, 1, 2).contiguous()

    def _apply_adapter(self, hidden, adapter_idx: int, memory, axis: str,
                       return_cross_attention_weights: bool):
        b, c, p, width = hidden.shape
        memory_tokens = int(memory.size(-2))
        if axis == "time":
            if memory.shape[:2] != (b, c):
                raise ValueError(
                    f"Time-axis adapter memory must be (B, C, M, D), got "
                    f"{tuple(memory.shape)} for hidden {tuple(hidden.shape)}.")
            query_tokens = hidden.reshape(b * c, p, width)
            kv_tokens = memory.reshape(b * c, memory_tokens, width)
        elif axis == "variate":
            if memory.shape[:2] != (b, p):
                raise ValueError(
                    f"Variate-axis adapter memory must be (B, P, M, D), got "
                    f"{tuple(memory.shape)} for hidden {tuple(hidden.shape)}.")
            query_tokens = hidden.permute(0, 2, 1, 3).contiguous().reshape(b * p, c, width)
            kv_tokens = memory.reshape(b * p, memory_tokens, width)
        else:
            raise ValueError(f"Unsupported adapter axis: {axis}")
        kwargs = {"need_weights": return_cross_attention_weights}
        if return_cross_attention_weights:
            kwargs["average_attn_weights"] = False
        context, weights = self.cross_attentions[adapter_idx](
            query=self.query_norms[adapter_idx](query_tokens),
            key=self.memory_norms[adapter_idx](kv_tokens),
            value=self.memory_norms[adapter_idx](kv_tokens), **kwargs)
        attn_gate = torch.tanh(self.attn_gate_alphas[adapter_idx])
        query_tokens = query_tokens + attn_gate * \
            self.adapter_output_projections[adapter_idx](context)
        ffn_gate = torch.tanh(self.ffn_gate_alphas[adapter_idx])
        query_tokens = query_tokens + ffn_gate * self.adapter_ffns[adapter_idx](
            self.adapter_ffn_norms[adapter_idx](query_tokens))
        if axis == "time":
            hidden = query_tokens.view(b, c, p, width)
        else:
            hidden = query_tokens.view(b, p, c, width)
            hidden = hidden.permute(0, 2, 1, 3).contiguous()
        return hidden, attn_gate, weights if return_cross_attention_weights else None

    # -- forward ------------------------------------------------------------ #
    def encode_reference_memory(self, win2, win2_mask):
        """Reference half of the forward: returns the adapter memories.

        Mirrors the reference path of ``forward`` exactly (same methods, same
        order), so the cached memory equals what a full forward computes.
        """
        ref_hidden, ref_patch_mask, ref_batch, _, ref_channels, ref_patches = \
            self._embed_patches(self.encoder2, win2, win2_mask)
        ref_rope = None
        if self.encoder2.use_rope:
            ref_rope = self.encoder2.rope_embedder(
                ref_patches, device=ref_hidden.device, dtype=ref_hidden.dtype)
        for layer_idx in range(self.encoder2.num_layers):
            ref_hidden = self._apply_encoder_layer(
                self.encoder2, ref_hidden, ref_patch_mask, layer_idx,
                ref_batch, ref_channels, ref_patches, ref_rope)
        selected_axes = {self._adapter_axis(i) for i in self.selected_layers}
        memory = {}
        if "time" in selected_axes:
            memory["time"] = self._resample_axis_memory(
                ref_hidden, ref_patch_mask, "time", False)[0]
        if "variate" in selected_axes:
            memory["variate"] = self._resample_axis_memory(
                ref_hidden, ref_patch_mask, "variate", False)[0]
        reference_last_hidden, _ = self._flatten_tokens(
            ref_hidden, ref_patch_mask, ref_batch, ref_channels, ref_patches)
        return memory, reference_last_hidden

    def encode_query(self, win1, win1_mask, memory):
        """Query half of the forward with a precomputed reference memory.

        Mirrors the query path of ``forward`` exactly; returns
        ``(local_embeddings, last_hidden, adapter_gates)``.
        """
        hidden, patch_mask, b, seq_len, c, num_patches = \
            self._embed_patches(self.encoder1, win1, win1_mask)
        rope_freqs = None
        if self.encoder1.use_rope:
            rope_freqs = self.encoder1.rope_embedder(
                num_patches, device=hidden.device, dtype=hidden.dtype)
        layer_index_to_adapter = {
            layer_idx: adapter_idx
            for adapter_idx, layer_idx in enumerate(self.selected_layers)
        }
        gates = []
        for layer_idx in range(self.encoder1.num_layers):
            hidden = self._apply_encoder_layer(
                self.encoder1, hidden, patch_mask, layer_idx,
                b, c, num_patches, rope_freqs)
            adapter_idx = layer_index_to_adapter.get(layer_idx)
            if adapter_idx is None:
                continue
            axis = self._adapter_axis(layer_idx)
            mem = memory[axis]
            if mem.shape[0] == 1 and b > 1:
                mem = mem.expand(b, *mem.shape[1:])
            if axis == "variate":
                mem = self._align_variate_memory(mem, hidden.size(2))
            hidden, gate, _ = self._apply_adapter(hidden, adapter_idx, mem, axis, False)
            gates.append(gate)
        local = self._project_hidden_to_local(
            self.encoder1, hidden, b, seq_len, c, num_patches)
        return local, hidden, gates

    def forward(self, win1, win1_mask, win2, win2_mask, return_dict: bool = False,
                return_cross_attention_weights: bool = False,
                return_resampler_attention_weights: bool = False,
                query_attention_mask=None, reference_attention_mask=None):
        if query_attention_mask is None:
            query_attention_mask = win1_mask
        elif query_attention_mask.shape != win1_mask.shape:
            raise ValueError("query attention mask shape does not match win1_mask")
        query_attention_mask = query_attention_mask.bool() & win1_mask.bool()
        if reference_attention_mask is None:
            reference_attention_mask = win2_mask
        elif reference_attention_mask.shape != win2_mask.shape:
            raise ValueError("reference attention mask shape does not match win2_mask")
        reference_attention_mask = reference_attention_mask.bool() & win2_mask.bool()

        memory, reference_last_hidden = self.encode_reference_memory(
            win2, reference_attention_mask)
        local, last_hidden, gates = self.encode_query(win1, query_attention_mask, memory)

        class_logits = self.anomaly_head(local).mean(dim=-2)
        logits = class_logits[..., 1] - class_logits[..., 0]
        logits = logits.masked_fill(~win1_mask.bool(), 0.0)
        query_reconstruction = self.query_reconstruction_head(local).squeeze(-1)
        if return_dict:
            return {
                "anomaly_logits": logits,
                "query_reconstruction": query_reconstruction,
                "query_local_embeddings": local,
                "memory_tokens": memory,
                "reference_last_hidden": reference_last_hidden,
                "gate": gates,
                "selected_layers": self.selected_layers,
            }
        return logits


# --------------------------------------------------------------------------- #
# loader: automatic download + SHA256 verification + strict load               #
# --------------------------------------------------------------------------- #
def _build_config():
    """Exact inference config of the published s38000 release (HF config.json)."""
    return SimpleNamespace(
        encoder=SimpleNamespace(
            d_model=512, d_proj=256, patch_size=16, num_layers=8,
            num_heads=8, d_ff_dropout=0.1, use_rope=True,
            activation="gelu", num_features=1, num_reference_tokens=1),
        dropout=0.1,
        mgm_memory_tokens=32,
        mgm_resampler_layers=1,
        flamingo_layers="2,4,6,7")


def _resolve_weights(checkpoint=None, cache_dir=None, local_files_only=False) -> str:
    """Resolve the s38000 weights path: explicit checkpoint → ANLU_CHECKPOINT
    env → automatic Hugging Face download (cached, first use only)."""
    checkpoint = checkpoint or os.environ.get("ANLU_CHECKPOINT")
    if checkpoint is None:
        from huggingface_hub import hf_hub_download
        if local_files_only:
            return hf_hub_download(MODEL_REPO, WEIGHTS_FILE, cache_dir=cache_dir,
                                   local_files_only=True)
        try:
            return hf_hub_download(MODEL_REPO, WEIGHTS_FILE, cache_dir=cache_dir,
                                   local_files_only=True)
        except Exception:
            print(f"[FT] s38000 weights not in cache — downloading automatically "
                  f"from HF {MODEL_REPO} ({WEIGHTS_FILE}, ~379 MB, first use only)...",
                  flush=True)
            return hf_hub_download(MODEL_REPO, WEIGHTS_FILE, cache_dir=cache_dir)
    path = Path(checkpoint).expanduser()
    if path.is_dir():
        path = path / WEIGHTS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return str(path.resolve())


def _verify_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHTS_SHA256:
        raise ValueError(
            f"checkpoint SHA256 mismatch: expected the published s38000 weights "
            f"({WEIGHTS_SHA256}), got {digest.hexdigest()} for {path}")
    return path


@lru_cache(maxsize=2)
def load_foundation_model(checkpoint: str | None = None, device: str = "cpu",
                          cache_dir: str | None = None,
                          local_files_only: bool = False):
    """Load the frozen s38000 foundation model (simple loader function).

    Auto-downloads the weights on first use (HF ``thu-sail-lab/Anlu``),
    verifies the release SHA256, and loads them into this file's rewrite with
    ``strict=True``. Cached per (checkpoint, device) so repeated FT instances
    share one copy. Returns the model in eval mode, all parameters frozen.
    """
    from safetensors.torch import load_file

    path = _verify_sha256(_resolve_weights(checkpoint, cache_dir, local_files_only))
    model = _ReferenceConditionedModel(_build_config())
    model.load_state_dict(load_file(path, device="cpu"), strict=True)
    return model.to(torch.device(device)).eval().requires_grad_(False)


# --------------------------------------------------------------------------- #
# FT manager                                                                    #
# --------------------------------------------------------------------------- #
class FT:
    """Foundation-model manager — owns the WHOLE embedding implementation.

    RAFA only hands FT the model name and the series; everything else
    (reference protocol, normalization, layer choice, batching, checkpoint
    resolution, download) lives here. The single public embedding entry
    point is :meth:`embed`, which dispatches on ``model_name`` to that
    model's own implementation (``_embed_<model_name>``) — new foundation
    models plug in by adding one method and one name in
    :attr:`VALID_MODELS`.

    Parameters
    ----------
    model_name : str
        Embedding model name; validated against :attr:`VALID_MODELS`
        (currently only ``"anlu"`` — the s38000 reference-conditioned model
        rewritten in this file).
    X : array-like or None
        The full series, ``(n,)`` or ``(n, C)``. Required at construction
        for models that need it — ``"anlu"`` is reference-conditioned and
        builds its reference prefix + normalization stats from ``X``
        (setup dispatches to ``_init_<model_name>``, mirroring how
        :meth:`embed` dispatches to ``_embed_<model_name>``). Models that
        need no series take ``X=None``.
    device : str or None
        Torch device; None picks CUDA when available, else CPU.
    batch_size : int or None
        Forward batch size for window embedding. If None, uses the
        ANLU_BATCH_SIZE environment variable, defaulting to 64.
    checkpoint : str or None
        Optional local path to the s38000 ``model.safetensors`` (file or
        containing directory). Default: automatic HF download with SHA256
        verification.
    cache_dir : str or None
        Hugging Face cache directory.
    reference_size : int
        Reference length: the first ``min(reference_size, n)`` samples of
        the series form the reference record (paper Sec 4.1 protocol).
        Default 10000.
    layer : str
        Which hidden layer to read: ``"local"`` (default; the model's last
        hidden layer output, 256-d), ``"anomaly"`` (directly before the
        detection logits, 128-d) or ``"encoder"`` (final block patch
        representations, 512-d).
    load : bool
        If True (default), load the model immediately.
    pool : str
        Per-window pooling: ``"mean"`` (default) averages over the token
        and channel axes; ``"flatten"`` preserves all hidden values. For
        ``local``/``anomaly`` this produces ``T * width`` features per
        channel; ``encoder`` flattens its patch-token representation.
    """

    VALID_MODELS = ("anlu",)
    VALID_LAYERS = ("local", "anomaly", "encoder")
    VALID_POOLS = ("mean", "flatten")

    def __init__(self, model_name="anlu", X=None, device=None, batch_size=None,
                 checkpoint=None, cache_dir=None, reference_size=10000,
                 layer="local", load=True, pool="mean"):
        name = str(model_name).lower()
        if name not in self.VALID_MODELS:
            raise ValueError(
                f"model_name={model_name!r} is not a valid foundation model. "
                f"Valid models: {', '.join(self.VALID_MODELS)}")
        if layer not in self.VALID_LAYERS:
            raise ValueError(
                f"layer={layer!r} is not supported; valid layers: "
                f"{', '.join(self.VALID_LAYERS)}")
        pool = str(pool).lower()
        if pool not in self.VALID_POOLS:
            raise ValueError(
                f"pool={pool!r} is not supported; valid pools: "
                f"{', '.join(self.VALID_POOLS)}")
        self.model_name = name
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if batch_size is None:
            batch_size = int(os.environ.get("ANLU_BATCH_SIZE", "64"))
        self.batch_size = int(batch_size)
        self.checkpoint = checkpoint
        self.cache_dir = cache_dir
        self.reference_size = int(reference_size)
        self.layer = str(layer)
        self.pool = pool
        self.model = None
        # Model-specific state (for "anlu": per-channel reference dicts with
        # keys ref, ref_mask, memory, mu, eta — see _init_anlu).
        self._channels = None
        if load:
            self.load()
        # Series setup is model-specific and happens HERE, not in the caller:
        # each model that needs the series implements ``_init_<model>(X)`` and
        # receives it at construction — the same dispatch pattern as
        # :meth:`embed` -> ``_embed_<model>``. Callers (RAFA) only pass the
        # model name, series, and pooling; they know nothing about references.
        init_handler = getattr(self, f"_init_{self.model_name}", None)
        if X is not None:
            if init_handler is None:
                raise ValueError(
                    f"model {self.model_name!r} takes no series at construction")
            init_handler(X)
        elif init_handler is not None:
            raise ValueError(
                f"model {self.model_name!r} needs the series at construction: "
                f"FT({self.model_name!r}, X)")

    def load(self) -> "FT":
        """Load the foundation model into ``self.model`` (idempotent, cached)."""
        if self.model is None:
            self.model = load_foundation_model(
                checkpoint=str(self.checkpoint) if self.checkpoint is not None else None,
                device=str(self.device), cache_dir=self.cache_dir)
        return self

    def _require_loaded(self):
        if self.model is None:
            self.load()
        return self.model

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    # ------------------------------------------------------------------ #
    @staticmethod
    def _stats(X: np.ndarray):
        """Per-channel mean / population std with the release's 1e-4 floor."""
        mu = X.mean(axis=0)
        eta = np.maximum(X.std(axis=0), 1e-4)
        return mu.astype(np.float32), eta.astype(np.float32)

    def _init_anlu(self, X):
        """anlu series setup — this model is reference-conditioned.

        ``X`` is the full series, ``(n,)`` or ``(n, C)`` (RAFA passes the
        globally normalized series). The reference is the first
        ``min(reference_size, n)`` samples; both the reference and every
        later window are normalized with the full-series per-channel
        statistics (paper eq. 7, ``full_query_shared``). The reference
        encoder + resampler run ONCE here; every later :meth:`embed` reuses
        the cached memory. The channel count ``C`` learned here also
        disambiguates flattened multivariate windows at embed time.
        """
        self._require_loaded()
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[:, None]
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError(f"X must be a nonempty 1D/2D array, got {X.shape}")
        n, C = X.shape
        mu, eta = self._stats(X)                       # full-series statistics
        R = X[:min(self.reference_size, n)]
        self._channels = []
        for c in range(C):
            mu_c, eta_c = float(mu[c]), float(eta[c])
            Rn = (R[:, c:c + 1] - mu_c) / eta_c
            ref = torch.from_numpy(Rn).unsqueeze(0).to(self.device)      # (1, L, 1)
            ref_mask = torch.ones(1, Rn.shape[0], dtype=torch.bool, device=self.device)
            with torch.inference_mode():
                memory, _ = self.model.encode_reference_memory(ref, ref_mask)
            self._channels.append({
                "ref": ref, "ref_mask": ref_mask, "memory": memory,
                "mu": mu_c, "eta": eta_c,
            })
        return self

    # ------------------------------------------------------------------ #
    def _embed_channel(self, Z2d, channel: dict, layer: str, normalize: bool,
                       batch_size: int) -> np.ndarray:
        """Embed one channel's windows ``(M, W)`` -> ``(M, E)``."""
        m = self._require_loaded()
        M, W = Z2d.shape
        bs = max(1, int(batch_size or self.batch_size))
        mu_t = torch.tensor(channel["mu"], dtype=torch.float32, device=self.device)
        eta_t = torch.tensor(channel["eta"], dtype=torch.float32, device=self.device)
        out = None
        with torch.inference_mode():
            for s in range(0, M, bs):
                zb = torch.from_numpy(Z2d[s:s + bs]).unsqueeze(-1).to(self.device)
                if normalize:
                    zb = (zb - mu_t) / eta_t
                mask = torch.ones(zb.shape[:2], dtype=torch.bool, device=self.device)
                local, hidden, _ = m.encode_query(zb, mask, channel["memory"])
                if layer == "local":
                    emb = local
                elif layer == "anomaly":
                    emb = local
                    for i in range(3):                            # Linear, GELU, Dropout(eval)
                        emb = m.anomaly_head[i](emb)
                elif layer == "encoder":
                    emb = hidden
                else:
                    raise ValueError(
                        f"unknown layer {layer!r}; expected one of {self.VALID_LAYERS}")
                if self.pool == "mean":
                    emb = emb.mean(dim=(1, 2))
                else:
                    emb = emb.flatten(start_dim=1)
                emb = emb.detach().cpu().numpy().astype(np.float32)
                if out is None:
                    out = np.empty((M, emb.shape[1]), dtype=np.float32)
                out[s:s + emb.shape[0]] = emb
        result = out if out is not None else np.zeros((0, 0), dtype=np.float32)
        if not np.isfinite(result).all():
            raise RuntimeError("FT.embed produced non-finite embeddings")
        return result

    def embed(self, Z) -> np.ndarray:
        """Embed raw windows with the chosen foundation model.

        The ONE public embedding entry point. Dispatches on ``model_name``
        to that model's own implementation (``_embed_<model_name>``).
        VectorDB applies it at BOTH ingest and query time, so stored vectors
        and queries live in the same embedding space and all distances are
        measured there.

        Parameters
        ----------
        Z : (M, W), (M, W*C) or (M, W, C) raw windows. Two-dimensional input
            is ``(M, W)`` when the series is univariate and flattened
            ``(M, W*C)`` when it is multivariate (the channel count is
            learned from the series at construction).

        Returns
        -------
        (M, E) float32 embeddings, finite. Multi-channel input concatenates
        the per-channel embeddings along E.
        """
        handler = getattr(self, f"_embed_{self.model_name}", None)
        if handler is None:
            raise ValueError(
                f"FT has no embed implementation for model {self.model_name!r}")
        return handler(Z)

    def _embed_anlu(self, Z) -> np.ndarray:
        """s38000 (``anlu``) implementation.

        Windows run through the query half of the model's forward with the
        cached reference memory. By default the selected hidden layer is
        mean-pooled per window; ``pool="flatten"`` instead flattens the
        selected hidden tensor. Windows are normalized with the full-series
        statistics (``full_query_shared``). Multi-channel input is embedded
        per channel and concatenated (the published model is univariate).
        """
        if not self._channels:
            raise RuntimeError(
                f"FT({self.model_name!r}) was constructed without a series")
        layer = self.layer
        Z = np.asarray(Z, dtype=np.float32)
        Cref = len(self._channels)
        if Z.ndim == 3:
            M, W, C = Z.shape
        elif Z.ndim == 2:
            M, dim = Z.shape
            if Cref > 1:
                if dim % Cref != 0:
                    raise ValueError(
                        f"flattened windows have dim={dim}, not divisible by "
                        f"the reference channel count {Cref}")
                W, C = dim // Cref, Cref
            else:
                W, C = dim, 1
            Z = Z.reshape(M, W, C)
        else:
            raise ValueError(f"Z must be (M, W), (M, W*C) or (M, W, C); got {Z.shape}")
        if C != Cref:
            raise ValueError(
                f"windows have {C} channels but the series had {Cref} "
                f"(construct FT with a matching series)")
        parts = [
            self._embed_channel(Z[:, :, c], self._channels[c], layer, True,
                                self.batch_size)
            for c in range(C)
        ]
        return parts[0] if C == 1 else np.concatenate(parts, axis=1)

    def __repr__(self):
        state = "loaded" if self.is_loaded else "not loaded"
        return f"FT(model_name={self.model_name!r}, {state})"
