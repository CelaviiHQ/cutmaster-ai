"""The Beat This! network, vendored, with our own spectrogram front end (L7 swaps, #2).

Vendored from https://github.com/CPJKU/beat_this at commit ``b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c``
(``beat_this/model/beat_tracker.py``, ``roformer.py``, ``inference.py``): the network, the
chunked prediction and the aggregation of the chunks, trimmed to what inference needs (no
training initialisation, no loss, no checkpoint downloader). The roformer part is adapted by the
authors from Phil Wang's BS-RoFormer (MIT).

    MIT License. Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria.
    Permission is hereby granted, free of charge, to any person obtaining a copy of this software
    and associated documentation files, to deal in the software without restriction, including
    without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
    and/or sell copies, subject to the above copyright notice and this permission notice being
    included in all copies or substantial portions of the software. The software is provided "as
    is", without warranty of any kind. (Full text: docs/THIRD_PARTY.md.)

What is ours: ``log_mel``, which replaces the package's ``LogMelSpect``. That one is a
``torchaudio.transforms.MelSpectrogram``, and torchaudio is in maintenance with wheels tied to a
torch version, so this module makes the same spectrogram from ``torch.stft`` and a Slaney mel
filter bank written in numpy (the settings are the package's: 22.05 kHz, 1024-point FFT, hop 441,
30 to 11000 Hz, 128 mels, magnitude, frame-length normalised, ``log1p(1000 x)``). The decoder
(ffmpeg) already delivers 22.05 kHz mono, so there is no resampling and no soxr.

torch, einops and rotary-embedding-torch are imported here, so import this module only when they
are installed (``utils.beat_this`` checks first). Nothing in this module reads a file or touches
the network.
"""

from __future__ import annotations

import inspect
import math
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
from rotary_embedding_torch import RotaryEmbedding
from torch import nn

__all__ = ["FPS", "SAMPLE_RATE", "build_model", "log_mel", "predict"]

SAMPLE_RATE = 22050
#: Frames of model output per second (hop 441 at 22.05 kHz).
FPS = 50
N_FFT = 1024
HOP = 441
N_MELS = 128
F_MIN = 30.0
F_MAX = 11000.0
LOG_MULTIPLIER = 1000.0
CHUNK = 1500
BORDER = 6


# ---------------------------------------------------------------------------
# Front end (ours)
# ---------------------------------------------------------------------------


def _hz_to_mel(freq: np.ndarray) -> np.ndarray:
    """Slaney's mel scale: linear below 1 kHz, logarithmic above (as torchaudio's ``slaney``)."""
    freq = np.asarray(freq, dtype=np.float64)
    f_sp = 200.0 / 3
    mels = freq / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    above = freq >= min_log_hz
    mels = np.where(
        above, min_log_mel + np.log(np.maximum(freq, 1e-10) / min_log_hz) / logstep, mels
    )
    return mels


def _mel_to_hz(mels: np.ndarray) -> np.ndarray:
    mels = np.asarray(mels, dtype=np.float64)
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(
        mels >= min_log_mel, min_log_hz * np.exp(logstep * (mels - min_log_mel)), f_sp * mels
    )


def mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> np.ndarray:
    """Triangular mel filters, shape ``(n_fft // 2 + 1, n_mels)``, no area normalisation.

    The same filters as ``torchaudio.functional.melscale_fbanks(..., norm=None,
    mel_scale="slaney")``, which is what the package's ``MelSpectrogram`` uses.
    """
    all_freqs = np.linspace(0, sample_rate // 2, n_fft // 2 + 1)
    pts = _mel_to_hz(np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2))
    diff = np.diff(pts)
    slopes = pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    return np.maximum(0.0, np.minimum(down, up)).astype(np.float32)


_FILTERS: dict[str, torch.Tensor] = {}


def log_mel(y, device: str | torch.device = "cpu") -> torch.Tensor:
    """Log-mel spectrogram of mono 22.05 kHz samples ``y``: a ``(frames, 128)`` float32 tensor.

    ``frames = len(y) // 441 + 1`` (the signal is reflect-padded by half a window, so frame ``i``
    is centred on sample ``441 i``: frame ``i`` is at ``i / 50`` seconds).
    """
    device = torch.device(device)
    x = torch.as_tensor(np.asarray(y, dtype=np.float32), device=device)
    window = torch.hann_window(N_FFT, device=device)
    spec = torch.stft(
        x,
        n_fft=N_FFT,
        hop_length=HOP,
        win_length=N_FFT,
        window=window,
        center=True,
        pad_mode="reflect",
        normalized=True,  # torchaudio's normalized="frame_length": scaled by n_fft ** -0.5
        return_complex=True,
    )
    magnitude = spec.abs()  # (freq, frames)
    key = str(device)
    if key not in _FILTERS:
        _FILTERS[key] = torch.from_numpy(mel_filterbank()).to(device)
    mel = torch.matmul(magnitude.transpose(0, 1), _FILTERS[key])
    return torch.log1p(LOG_MULTIPLIER * mel)


# ---------------------------------------------------------------------------
# Network (vendored)
# ---------------------------------------------------------------------------


class _RMSNorm(nn.Module):
    def __init__(self, size, dim=-1):
        super().__init__()
        self.scale = size**0.5
        if dim >= 0:
            raise ValueError(f"dim must be negative, got {dim}")
        self.gamma = nn.Parameter(torch.ones((size,) + (1,) * (abs(dim) - 1)))
        self.dim = dim

    def forward(self, x):
        return F.normalize(x, dim=self.dim) * self.scale * self.gamma


class _FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0, dim_out=None):
        super().__init__()
        if dim_out is None:
            dim_out = dim
        dim_inner = int(dim * mult)
        self.activation = nn.GELU()
        self.net = nn.Sequential(
            _RMSNorm(dim),
            nn.Linear(dim, dim_inner),
            self.activation,
            nn.Dropout(dropout),
            nn.Linear(dim_inner, dim_out),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class _Attend(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = dropout

    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )


class _Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0, rotary_embed=None, gating=True):
        super().__init__()
        self.heads = heads
        dim_inner = heads * dim_head
        self.rotary_embed = rotary_embed
        self.attend = _Attend(dropout=dropout)
        self.norm = _RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads) if gating else None
        self.to_out = nn.Sequential(nn.Linear(dim_inner, dim, bias=False), nn.Dropout(dropout))

    def forward(self, x):
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
        if self.rotary_embed is not None:
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)
        out = self.attend(q, k, v)
        if self.to_gates is not None:
            gates = self.to_gates(x)
            out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class _Transformer(nn.Module):
    def __init__(
        self,
        *,
        dim,
        depth,
        dim_head=32,
        heads=16,
        attn_dropout=0.1,
        ff_dropout=0.1,
        ff_mult=4,
        norm_output=True,
        rotary_embed=None,
        gating=True,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            ff = _FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout)
            self.layers.append(
                nn.ModuleList(
                    [
                        _Attention(
                            dim=dim,
                            dim_head=dim_head,
                            heads=heads,
                            dropout=attn_dropout,
                            rotary_embed=rotary_embed,
                            gating=gating,
                        ),
                        ff,
                    ]
                )
            )
        self.norm = _RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class _PartialFTTransformer(nn.Module):
    """Self-attention and a feed-forward block once across frequencies and once across time."""

    def __init__(self, dim, dim_head, n_head, rotary_embed, dropout):
        super().__init__()
        assert dim % dim_head == 0 and dim // dim_head == n_head
        self.attnF = _Attention(
            dim, heads=n_head, dim_head=dim_head, dropout=dropout, rotary_embed=rotary_embed
        )
        self.ffF = _FeedForward(dim, dropout=dropout)
        self.attnT = _Attention(
            dim, heads=n_head, dim_head=dim_head, dropout=dropout, rotary_embed=rotary_embed
        )
        self.ffT = _FeedForward(dim, dropout=dropout)

    def forward(self, x):
        b = len(x)
        x = rearrange(x, "b c f t -> (b t) f c")
        x = x + self.attnF(x)
        x = x + self.ffF(x)
        x = rearrange(x, "(b t) f c ->(b f) t c", b=b)
        x = x + self.attnT(x)
        x = x + self.ffT(x)
        return rearrange(x, "(b f) t c -> b c f t", b=b)


class _SumHead(nn.Module):
    """Beat logits are the sum of the beat and downbeat outputs (fewer downbeats that are no beat)."""

    def __init__(self, input_dim):
        super().__init__()
        self.beat_downbeat_lin = nn.Linear(input_dim, 2)

    def forward(self, x):
        beat, downbeat = rearrange(self.beat_downbeat_lin(x), "b t c -> c b t", c=2)
        return {"beat": beat.float() + downbeat.float(), "downbeat": downbeat}


class BeatThis(nn.Module):
    """Spectrogram ``(batch, frames, 128)`` in; ``{"beat", "downbeat"}`` logits ``(batch, frames)`` out."""

    def __init__(
        self,
        spect_dim: int = 128,
        transformer_dim: int = 512,
        ff_mult: int = 4,
        n_layers: int = 6,
        head_dim: int = 32,
        stem_dim: int = 32,
        dropout: dict | None = None,
        sum_head: bool = True,
        partial_transformers: bool = True,
    ):
        super().__init__()
        dropout = dropout or {"frontend": 0.1, "transformer": 0.2}
        if not sum_head or not partial_transformers:
            raise ValueError("only the published configuration (sum head, partial transformers)")
        rotary_embed = RotaryEmbedding(head_dim)  # shared by the frontend and the transformer
        stem = nn.Sequential(
            OrderedDict(
                rearrange_tf=Rearrange("b t f -> b f t"),
                bn1d=nn.BatchNorm1d(spect_dim),
                add_channel=Rearrange("b f t -> b 1 f t"),
                conv2d=nn.Conv2d(1, stem_dim, (4, 3), stride=(4, 1), padding=(0, 1), bias=False),
                bn2d=nn.BatchNorm2d(stem_dim),
                activation=nn.GELU(),
            )
        )
        spect_dim //= 4  # frequencies were convolved with stride 4
        blocks = []
        dim = stem_dim
        for _ in range(3):
            blocks.append(
                nn.Sequential(
                    OrderedDict(
                        partial=_PartialFTTransformer(
                            dim, head_dim, dim // head_dim, rotary_embed, dropout["frontend"]
                        ),
                        conv2d=nn.Conv2d(
                            dim, dim * 2, (2, 3), stride=(2, 1), padding=(0, 1), bias=False
                        ),
                        norm=nn.BatchNorm2d(dim * 2),
                        activation=nn.GELU(),
                    )
                )
            )
            dim *= 2
            spect_dim //= 2  # frequencies were convolved with stride 2
        self.frontend = nn.Sequential(
            OrderedDict(
                stem=stem,
                blocks=nn.Sequential(*blocks),
                concat=Rearrange("b c f t -> b t (c f)"),
                linear=nn.Linear(dim * spect_dim, transformer_dim),
            )
        )
        assert transformer_dim % head_dim == 0
        self.transformer_blocks = _Transformer(
            dim=transformer_dim,
            depth=n_layers,
            heads=transformer_dim // head_dim,
            attn_dropout=dropout["transformer"],
            ff_dropout=dropout["transformer"],
            rotary_embed=rotary_embed,
            ff_mult=ff_mult,
            dim_head=head_dim,
            norm_output=True,
        )
        self.task_heads = _SumHead(transformer_dim)

    def forward(self, x):
        return self.task_heads(self.transformer_blocks(self.frontend(x)))


def build_model(checkpoint: dict, device: str | torch.device = "cpu") -> BeatThis:
    """The network a Lightning checkpoint (``state_dict`` under ``model.``) describes, in eval mode.

    Loads strictly: a checkpoint that does not fit raises. ``checkpoint`` comes from
    ``torch.load(..., weights_only=True)``.
    """
    wanted = set(inspect.signature(BeatThis).parameters)
    hparams = {k: v for k, v in checkpoint["hyper_parameters"].items() if k in wanted}
    model = BeatThis(**hparams)
    state = {
        key.replace("model.", "", 1).replace("_orig_mod.", ""): value
        for key, value in checkpoint["state_dict"].items()
    }
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Chunked prediction (vendored from inference.py)
# ---------------------------------------------------------------------------


def _split(spect: torch.Tensor, chunk: int, border: int):
    """Chunks of ``chunk`` frames that overlap by ``border`` on each side, and their start frames."""
    starts = np.arange(-border, len(spect) - border, chunk - 2 * border)
    if len(spect) > chunk - 2 * border:
        starts[-1] = len(spect) - (chunk - border)  # the last chunk ends at the end of the piece
    chunks = []
    for start in starts:
        piece = spect[max(start, 0) : min(start + chunk, len(spect))]
        left = max(0, -start)
        right = max(0, min(border, start + chunk - len(spect)))
        chunks.append(F.pad(piece, (0, 0, left, right), "constant", 0) if left or right else piece)
    return chunks, starts


def predict(model: BeatThis, spect: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Framewise beat and downbeat logits of a whole piece (``(frames, 128)`` in; two float32 arrays out)."""
    chunks, starts = _split(spect, CHUNK, BORDER)
    beat = torch.full((len(spect),), -1000.0, device=spect.device)
    down = torch.full((len(spect),), -1000.0, device=spect.device)
    with torch.inference_mode():
        preds = [model(chunk.unsqueeze(0)) for chunk in chunks]
    # earlier chunks win where two overlap: write the later ones first
    for start, pred in reversed(list(zip(starts, preds, strict=True))):
        lo, hi = start + BORDER, start + CHUNK - BORDER
        beat[lo:hi] = pred["beat"][0][BORDER:-BORDER]
        down[lo:hi] = pred["downbeat"][0][BORDER:-BORDER]
    return beat.float().cpu().numpy(), down.float().cpu().numpy()
