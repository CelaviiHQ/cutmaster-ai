"""OmniShotCut network, vendored for inference (#1 shot cuts).

Copied from https://github.com/UVA-Computer-Vision-Lab/OmniShotCut at commit
4f8033cbf352e3ce183d32567b51b41250105b74 (``omnishotcut/architecture/{model,backbone,
position_encoding,transformer}.py``), the model of "OmniShotCut" (UVA Computer Vision Lab, 2026,
arXiv 2604.24762). The repository and its weights are MIT licensed; the backbone, position encoding
and transformer files are modified from DETR (Facebook, Apache-2.0) and keep that notice below.

Changes from the authors' code, none of which touch a layer name or shape (their weights load into
it with ``strict=True``): training code (losses, auxiliary outputs, the ``MLP`` helper, distributed
helpers, augmentation) is removed; the ResNet-18 is built with ``weights=None`` (the authors' build
asks torchvision for the ImageNet weights, which downloads them, only for the checkpoint to
overwrite them); the decoder returns only its last layer; the ``breakpoint()`` in the decoder's
non-intermediate path is gone; a batch of equally sized frames needs no padding mask, so the mask is
all False and ``NestedTensor`` is a plain pair. The module imports torch and torchvision and nothing
else, and building the network has no side effect beyond drawing parameters from torch's default
generator (``utils.omnishotcut`` builds it inside ``torch.random.fork_rng``).

MIT License (OmniShotCut)

Copyright (c) 2026 UVA Computer Vision Lab

Permission is hereby granted, free of charge, to any person obtaining a copy of this software,
model weights, and associated documentation files (the "Software"), to deal in the Software
without restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

The transformer is DETR's copy of ``torch.nn.Transformer`` (PyTorch, BSD-3-Clause) with changes.
The Apache-2.0 licence text is in ``LICENSES/Apache-2.0.txt`` of the repository.

Apache License 2.0 (DETR), Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License"); you may not use the DETR-derived
parts of this file except in compliance with the License. You may obtain a copy of the License at
http://www.apache.org/licenses/LICENSE-2.0. Unless required by applicable law or agreed to in
writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific
language governing permissions and limitations under the License.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.models import resnet18
from torchvision.models._utils import IntermediateLayerGetter

__all__ = ["OmniShotCut", "build_model"]


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm2d with fixed statistics and affine parameters (DETR's)."""

    def __init__(self, n):
        super().__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        state_dict.pop(prefix + "num_batches_tracked", None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x):
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        scale = w * (rv + 1e-5).rsqrt()
        return x * scale + (b - rm * scale)


class Backbone(nn.Module):
    """ResNet-18 (no pretrained weights) with frozen batch norm, last stage only."""

    def __init__(self):
        super().__init__()
        net = resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
        self.body = IntermediateLayerGetter(net, return_layers={"layer4": "0"})
        self.num_channels = 512

    def forward(self, x):
        return self.body(x)["0"]


class PositionEmbeddingSine(nn.Module):
    """Sine position embedding over (frame, row, column) for a window of frames (VisTR's 3-D form
    of DETR's), normalised; every position is valid so the mask is all False."""

    def __init__(self, num_pos_feats, num_frames, temperature=10000):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.frames = num_frames
        self.temperature = temperature
        self.scale = 2 * math.pi

    def forward(self, x):
        n, _, h, w = x.shape
        ones = torch.ones(n // self.frames, self.frames, h, w, dtype=torch.float32, device=x.device)
        z = ones.cumsum(1)
        y = ones.cumsum(2)
        xx = ones.cumsum(3)
        eps = 1e-6
        z = z / (z[:, -1:, :, :] + eps) * self.scale
        y = y / (y[:, :, -1:, :] + eps) * self.scale
        xx = xx / (xx[:, :, :, -1:] + eps) * self.scale
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        def embed(e):
            e = e[:, :, :, :, None] / dim_t
            return torch.stack((e[..., 0::2].sin(), e[..., 1::2].cos()), dim=5).flatten(4)

        pos = torch.cat((embed(z), embed(y), embed(xx)), dim=4).permute(0, 1, 4, 2, 3)
        return pos.to(x.dtype)


class Joiner(nn.Sequential):
    """Backbone and position embedding, named ``0`` and ``1`` as the checkpoint expects."""

    def forward(self, x):
        feat = self[0](x)
        return feat, self[1](feat)


def _clones(module, n):
    return nn.ModuleList(copy.deepcopy(module) for _ in range(n))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, pos):
        q = k = src + pos
        src = self.norm1(src + self.dropout1(self.self_attn(q, k, value=src)[0]))
        src2 = self.linear2(self.dropout(F.relu(self.linear1(src))))
        return self.norm2(src + self.dropout2(src2))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt, memory, pos, query_pos):
        q = k = tgt + query_pos
        tgt = self.norm1(tgt + self.dropout1(self.self_attn(q, k, value=tgt)[0]))
        attended = self.multihead_attn(query=tgt + query_pos, key=memory + pos, value=memory)[0]
        tgt = self.norm2(tgt + self.dropout2(attended))
        tgt2 = self.linear2(self.dropout(F.relu(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout3(tgt2))


class _Encoder(nn.Module):
    def __init__(self, layer, num_layers):
        super().__init__()
        self.layers = _clones(layer, num_layers)

    def forward(self, src, pos):
        for layer in self.layers:
            src = layer(src, pos)
        return src


class _Decoder(nn.Module):
    def __init__(self, layer, num_layers, d_model):
        super().__init__()
        self.layers = _clones(layer, num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tgt, memory, pos, query_pos):
        for layer in self.layers:
            tgt = layer(tgt, memory, pos, query_pos)
        return self.norm(tgt)


class Transformer(nn.Module):
    """DETR's transformer (post-norm), returning the decoder's last layer only."""

    def __init__(
        self, d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout
    ):
        super().__init__()
        self.encoder = _Encoder(
            EncoderLayer(d_model, nhead, dim_feedforward, dropout), num_encoder_layers
        )
        self.decoder = _Decoder(
            DecoderLayer(d_model, nhead, dim_feedforward, dropout), num_decoder_layers, d_model
        )
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        self.d_model = d_model

    def forward(self, src, query_embed, pos_embed):
        src = src.flatten(2).permute(2, 0, 1)  # (F*H*W, B, C)
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1)
        query_embed = query_embed.unsqueeze(1).repeat(1, src.shape[1], 1)  # (Q, B, C)
        memory = self.encoder(src, pos_embed)
        out = self.decoder(torch.zeros_like(query_embed), memory, pos_embed, query_embed)
        return out.transpose(0, 1)  # (B, Q, C)


class OmniShotCut(nn.Module):
    """Windows of ``num_frames`` frames in, per-query labels and shot ends out."""

    def __init__(self, hp: dict):
        super().__init__()
        self.num_frames = hp["max_process_window_length"]
        self.backbone = Joiner(
            Backbone(), PositionEmbeddingSine(hp["hidden_dim"] // 3, self.num_frames)
        )
        self.transformer = Transformer(
            hp["hidden_dim"],
            hp["nheads"],
            hp["enc_layers"],
            hp["dec_layers"],
            hp["dim_feedforward"],
            hp["dropout"],
        )
        d = hp["hidden_dim"]
        self.intra_relation_class_embed = nn.Linear(d, hp["num_intra_relation_classes"])
        self.inter_relation_class_embed = nn.Linear(d, hp["num_inter_relation_classes"])
        self.range_class_embed = nn.Linear(d, self.num_frames + 2)
        self.query_embed = nn.Embedding(hp["num_queries"], d)
        self.input_proj = nn.Conv2d(self.backbone[0].num_channels, d, kernel_size=1)

    def forward(self, video: Tensor) -> dict[str, Tensor]:
        """``video`` is ``[B, num_frames, 3, H, W]``, normalised. Returns ``intra_clip_logits``,
        ``inter_clip_logits`` and ``pred_shot_logits``, each ``[B, num_queries, classes + 1]``."""
        b = video.shape[0]
        feat, pos = self.backbone(video.flatten(0, 1))  # one image per frame
        src = self.input_proj(feat)
        n, c, h, w = src.shape
        src = src.reshape(b, self.num_frames, c, h, w).permute(0, 2, 1, 3, 4).flatten(-2)
        pos = pos.permute(0, 2, 1, 3, 4).flatten(-2)
        hs = self.transformer(src, self.query_embed.weight, pos)
        return {
            "intra_clip_logits": self.intra_relation_class_embed(hs),
            "inter_clip_logits": self.inter_relation_class_embed(hs),
            "pred_shot_logits": self.range_class_embed(hs),
        }


def build_model(hp: dict) -> OmniShotCut:
    """The network for the hyper-parameters ``hp`` (see ``utils.omnishotcut.HYPER``)."""
    return OmniShotCut(hp)
