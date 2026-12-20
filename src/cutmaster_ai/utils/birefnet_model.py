"""BiRefNet and BiRefNet_lite, inference only, as plain ``torch`` modules (L7 swaps, feature 10).

This is the network of ``ZhengPeng7/BiRefNet_lite`` (and ``ZhengPeng7/BiRefNet``) written out here,
so the weights load into it from a ``model.safetensors`` file and **nothing is fetched from a model
repository and run**: no ``trust_remote_code``, no ``from_pretrained``, no ``transformers`` import.
It needs only ``torch`` and ``torchvision`` (for ``deform_conv2d``).

Provenance and licences (also in ``docs/THIRD_PARTY.md``):

BiRefNet (Bilateral Reference for High-Resolution Dichotomous Image Segmentation, Zheng et al.).
Source: ``birefnet.py`` of ``ZhengPeng7/BiRefNet_lite`` at revision
``aa62cd87eafb9cc43056d08ef3615a14628b831d`` (the full model's file differs by one line, the
backbone index), https://github.com/ZhengPeng7/BiRefNet. It contains the Swin Transformer backbone
(https://github.com/microsoft/Swin-Transformer; written by Ze Liu, Yutong Lin and Yixuan Wei), which
is also copied here. Both are MIT licensed; their permission notices follow in full, as the licence
requires. They are repeated in ``docs/THIRD_PARTY.md``.

BiRefNet:

    MIT License

    Copyright (c) 2024 ZhengPeng

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Swin Transformer:

    MIT License

    Copyright (c) Microsoft Corporation.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Three small helpers (``DropPath``, ``to_2tuple``, ``trunc_normal_``) that the original takes from
``timm`` (Apache-2.0, Ross Wightman) are not needed here: this file is for inference, where
``DropPath`` is the identity and the weights are loaded, not initialised. None of ``timm`` is copied.

What was changed from the original, and nothing else (the output is the same up to float rounding,
which ``tests/test_l7_birefnet.py`` checks against the stored list of keys and shapes, and the gated
real-model test against the ONNX export; the logits were also compared once with the original code
while porting, by a throwaway script):

* Only the two configurations the weights were published for: ``swin_v1_t`` (lite) and ``swin_v1_l``
  (full), with the settings of the original ``Config`` fixed (multi-scale input by concatenation,
  deformable ASPP decoder, ``BasicDecBlk``, one squeeze block, patch-split decoder input).
* No training code: no losses, no deep supervision outputs, no ``kornia`` Laplacian, no dropout, no
  stochastic depth, no checkpointing, no pretrained-backbone loading, no ``eval``-built modules.
* ``einops.rearrange`` is a reshape and a permute; the window shift mask is built from Python ints.
* ``forward`` returns the final logit map (the last of the original's outputs), shape (B, 1, H, W).

``build`` makes the network on the ``meta`` device (no memory, no initialisation, no network), and
``load_weights`` fills it from a state dict with ``strict`` key checking. Nothing here imports
``timm``, ``transformers``, ``kornia`` or ``einops``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d

__all__ = ["BACKBONES", "BiRefNet", "build", "deform_conv_probe", "load_weights"]

#: backbone -> (embed_dim, depths, num_heads, window_size, channels of the decoder), the numbers of the
#: original ``swin_v1_t`` / ``swin_v1_l`` and ``lateral_channels_in_collection`` (doubled: the
#: original concatenates the features of the image and of its half-size copy).
BACKBONES = {
    "swin_v1_t": (96, (2, 2, 6, 2), (3, 6, 12, 24), 7, (1536, 768, 384, 192)),
    "swin_v1_l": (192, (2, 2, 18, 2), (6, 12, 24, 48), 12, (3072, 1536, 768, 384)),
}


# ---------------------------------------------------------------------------
# Swin Transformer backbone (Microsoft, MIT)
# ---------------------------------------------------------------------------


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def window_partition(x, window_size):
    """(B, H, W, C) -> (num_windows * B, window_size, window_size, C)."""
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)


def window_reverse(windows, window_size, H, W):
    """(num_windows * B, window_size, window_size, C) -> (B, H, W, C)."""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    """Window multi-head self attention with a relative position bias (shifted or not)."""

    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        coords = torch.stack(
            torch.meshgrid([torch.arange(window_size), torch.arange(window_size)], indexing="ij")
        )
        flat = torch.flatten(coords, 1)
        rel = (flat[:, :, None] - flat[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += window_size - 1
        rel[:, :, 1] += window_size - 1
        rel[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", rel.sum(-1))
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B_, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = q @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size * self.window_size, self.window_size * self.window_size, -1
        )
        attn = attn + bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)
        return self.proj((attn @ v).transpose(1, 2).reshape(B_, N, C))


class SwinBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size, shift_size):
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * 4.0))

    def forward(self, x, mask_matrix, H, W):
        B, L, C = x.shape
        ws = self.window_size
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)
        pad_r = (ws - W % ws) % ws
        pad_b = (ws - H % ws) % ws
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, Hp, Wp, _ = x.shape
        if self.shift_size > 0:
            shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            shifted, attn_mask = x, None
        windows = window_partition(shifted, ws).view(-1, ws * ws, C)
        windows = self.attn(windows, mask=attn_mask).view(-1, ws, ws, C)
        shifted = window_reverse(windows, ws, Hp, Wp)
        if self.shift_size > 0:
            x = torch.roll(shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted
        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()
        x = shortcut + x.view(B, H * W, C)
        return x + self.mlp(self.norm2(x))


class PatchMerging(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        if H % 2 == 1 or W % 2 == 1:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        x = torch.cat(
            [x[:, 0::2, 0::2, :], x[:, 1::2, 0::2, :], x[:, 0::2, 1::2, :], x[:, 1::2, 1::2, :]], -1
        )
        return self.reduction(self.norm(x.view(B, -1, 4 * C)))


class SwinStage(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size, downsample):
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.blocks = nn.ModuleList(
            SwinBlock(dim, num_heads, window_size, 0 if i % 2 == 0 else window_size // 2)
            for i in range(depth)
        )
        self.downsample = PatchMerging(dim) if downsample else None

    def _shift_mask(self, H, W, device, dtype):
        ws = self.window_size
        Hp, Wp = math.ceil(H / ws) * ws, math.ceil(W / ws) * ws
        img_mask = torch.zeros((1, Hp, Wp, 1), device=device)
        slices = (slice(0, -ws), slice(-ws, -self.shift_size), slice(-self.shift_size, None))
        cnt = 0
        for h in slices:
            for w in slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        windows = window_partition(img_mask, ws).view(-1, ws * ws)
        mask = windows.unsqueeze(1) - windows.unsqueeze(2)
        return mask.masked_fill(mask != 0, -100.0).masked_fill(mask == 0, 0.0).to(dtype)

    def forward(self, x, H, W):
        mask = self._shift_mask(H, W, x.device, x.dtype)
        for blk in self.blocks:
            x = blk(x, mask, H, W)
        if self.downsample is not None:
            return x, H, W, self.downsample(x, H, W), (H + 1) // 2, (W + 1) // 2
        return x, H, W, x, H, W


class PatchEmbed(nn.Module):
    def __init__(self, patch_size=4, in_channels=3, embed_dim=96):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        _, _, H, W = x.size()
        if W % self.patch_size != 0:
            x = F.pad(x, (0, self.patch_size - W % self.patch_size))
        if H % self.patch_size != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size - H % self.patch_size))
        x = self.proj(x)
        Wh, Ww = x.size(2), x.size(3)
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x.transpose(1, 2).view(-1, self.embed_dim, Wh, Ww)


class SwinTransformer(nn.Module):
    """Swin backbone returning the four stage outputs (each normalised, channels first)."""

    def __init__(self, embed_dim, depths, num_heads, window_size):
        super().__init__()
        self.num_layers = len(depths)
        self.patch_embed = PatchEmbed(4, 3, embed_dim)
        self.layers = nn.ModuleList(
            SwinStage(
                int(embed_dim * 2**i),
                depths[i],
                num_heads[i],
                window_size,
                downsample=i < self.num_layers - 1,
            )
            for i in range(self.num_layers)
        )
        self.num_features = [int(embed_dim * 2**i) for i in range(self.num_layers)]
        for i in range(self.num_layers):
            self.add_module(f"norm{i}", nn.LayerNorm(self.num_features[i]))

    def forward(self, x):
        x = self.patch_embed(x)
        Wh, Ww = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)
        outs = []
        for i, layer in enumerate(self.layers):
            x_out, H, W, x, Wh, Ww = layer(x, Wh, Ww)
            x_out = getattr(self, f"norm{i}")(x_out)
            outs.append(x_out.view(-1, H, W, self.num_features[i]).permute(0, 3, 1, 2).contiguous())
        return tuple(outs)


# ---------------------------------------------------------------------------
# Decoder (BiRefNet, MIT)
# ---------------------------------------------------------------------------


class DeformableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.stride = (stride, stride)
        self.padding = padding
        k = (kernel_size, kernel_size)
        self.offset_conv = nn.Conv2d(in_channels, 2 * k[0] * k[1], k, stride, padding, bias=True)
        self.modulator_conv = nn.Conv2d(in_channels, 1 * k[0] * k[1], k, stride, padding, bias=True)
        self.regular_conv = nn.Conv2d(in_channels, out_channels, k, stride, padding, bias=bias)

    def forward(self, x):
        offset = self.offset_conv(x)
        modulator = 2.0 * torch.sigmoid(self.modulator_conv(x))
        return deform_conv2d(
            input=x,
            offset=offset,
            weight=self.regular_conv.weight,
            bias=self.regular_conv.bias,
            padding=self.padding,
            mask=modulator,
            stride=self.stride,
        )


class _ASPPModuleDeformable(nn.Module):
    def __init__(self, in_channels, planes, kernel_size, padding):
        super().__init__()
        self.atrous_conv = DeformableConv2d(in_channels, planes, kernel_size, 1, padding, False)
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.atrous_conv(x)))


class ASPPDeformable(nn.Module):
    def __init__(self, in_channels, out_channels=None, parallel_block_sizes=(1, 3, 7)):
        super().__init__()
        out_channels = out_channels or in_channels
        inner = 256
        self.aspp1 = _ASPPModuleDeformable(in_channels, inner, 1, padding=0)
        self.aspp_deforms = nn.ModuleList(
            _ASPPModuleDeformable(in_channels, inner, size, padding=int(size // 2))
            for size in parallel_block_sizes
        )
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, inner, 1, stride=1, bias=False),
            nn.BatchNorm2d(inner),
            nn.ReLU(inplace=True),
        )
        self.conv1 = nn.Conv2d(inner * (2 + len(self.aspp_deforms)), out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.aspp1(x)
        deforms = [block(x) for block in self.aspp_deforms]
        x5 = F.interpolate(
            self.global_avg_pool(x), size=x1.size()[2:], mode="bilinear", align_corners=True
        )
        x = torch.cat((x1, *deforms, x5), dim=1)
        return self.relu(self.bn1(self.conv1(x)))


class BasicDecBlk(nn.Module):
    def __init__(self, in_channels, out_channels, inter_channels=64):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 3, 1, padding=1)
        self.relu_in = nn.ReLU(inplace=True)
        self.dec_att = ASPPDeformable(in_channels=inter_channels)
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
        self.bn_in = nn.BatchNorm2d(inter_channels)
        self.bn_out = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.relu_in(self.bn_in(self.conv_in(x)))
        return self.bn_out(self.conv_out(self.dec_att(x)))


class SimpleConvs(nn.Module):
    def __init__(self, in_channels, out_channels, inter_channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, inter_channels, 3, 1, 1)
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, 1)

    def forward(self, x):
        return self.conv_out(self.conv1(x))


class LateralBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, 1, 0)

    def forward(self, x):
        return self.conv(x)


def _patches(image, ref):
    """``b c (hg h) (wg w) -> b (c hg wg) h w`` with the grid taken from ``ref``'s size."""
    gh, gw = image.shape[-2] // ref.shape[-2], image.shape[-1] // ref.shape[-1]
    b, c, H, W = image.shape
    x = image.reshape(b, c, gh, H // gh, gw, W // gw).permute(0, 1, 2, 4, 3, 5)
    return x.reshape(b, c * gh * gw, H // gh, W // gw)


def _up(x, like):
    return F.interpolate(x, size=like.shape[2:], mode="bilinear", align_corners=True)


class Decoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        n = channels[0] // 8  # the original indexes its option list with ``ipt_cha_opt = 1``
        self.ipt_blk5 = SimpleConvs(2**10 * 3, channels[0] // 8, 64)
        self.ipt_blk4 = SimpleConvs(2**8 * 3, channels[0] // 8, 64)
        self.ipt_blk3 = SimpleConvs(2**6 * 3, channels[1] // 8, 64)
        self.ipt_blk2 = SimpleConvs(2**4 * 3, channels[2] // 8, 64)
        self.ipt_blk1 = SimpleConvs(2**0 * 3, channels[3] // 8, 64)
        self.decoder_block4 = BasicDecBlk(channels[0] + n, channels[1])
        self.decoder_block3 = BasicDecBlk(channels[1] + n, channels[2])
        self.decoder_block2 = BasicDecBlk(channels[2] + channels[1] // 8, channels[3])
        self.decoder_block1 = BasicDecBlk(channels[3] + channels[2] // 8, channels[3] // 2)
        self.conv_out1 = nn.Sequential(nn.Conv2d(channels[3] // 2 + channels[3] // 8, 1, 1, 1, 0))
        self.lateral_block4 = LateralBlock(channels[1], channels[1])
        self.lateral_block3 = LateralBlock(channels[2], channels[2])
        self.lateral_block2 = LateralBlock(channels[3], channels[3])
        # The weights carry the deep-supervision heads too (the multi-scale predictions are only
        # used in training); the gradient-attention branch below is part of the inference path.
        self.conv_ms_spvn_4 = nn.Conv2d(channels[1], 1, 1, 1, 0)
        self.conv_ms_spvn_3 = nn.Conv2d(channels[2], 1, 1, 1, 0)
        self.conv_ms_spvn_2 = nn.Conv2d(channels[3], 1, 1, 1, 0)
        for i, ch in ((4, channels[1]), (3, channels[2]), (2, channels[3])):
            setattr(
                self,
                f"gdt_convs_{i}",
                nn.Sequential(
                    nn.Conv2d(ch, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(inplace=True)
                ),
            )
            setattr(self, f"gdt_convs_pred_{i}", nn.Sequential(nn.Conv2d(16, 1, 1, 1, 0)))
            setattr(self, f"gdt_convs_attn_{i}", nn.Sequential(nn.Conv2d(16, 1, 1, 1, 0)))

    def forward(self, x, x1, x2, x3, x4):
        x4 = torch.cat((x4, self.ipt_blk5(_up(_patches(x, x4), x4))), 1)
        p4 = self.decoder_block4(x4)
        p4 = p4 * self.gdt_convs_attn_4(self.gdt_convs_4(p4)).sigmoid()
        _p3 = _up(p4, x3) + self.lateral_block4(x3)

        _p3 = torch.cat((_p3, self.ipt_blk4(_up(_patches(x, _p3), x3))), 1)
        p3 = self.decoder_block3(_p3)
        p3 = p3 * self.gdt_convs_attn_3(self.gdt_convs_3(p3)).sigmoid()
        _p2 = _up(p3, x2) + self.lateral_block3(x2)

        _p2 = torch.cat((_p2, self.ipt_blk3(_up(_patches(x, _p2), x2))), 1)
        p2 = self.decoder_block2(_p2)
        p2 = p2 * self.gdt_convs_attn_2(self.gdt_convs_2(p2)).sigmoid()
        _p1 = _up(p2, x1) + self.lateral_block2(x1)

        _p1 = torch.cat((_p1, self.ipt_blk2(_up(_patches(x, _p1), x1))), 1)
        _p1 = self.decoder_block1(_p1)
        _p1 = _up(_p1, x)

        _p1 = torch.cat((_p1, self.ipt_blk1(_up(_patches(x, _p1), x))), 1)
        return self.conv_out1(_p1)


class BiRefNet(nn.Module):
    """BiRefNet for inference: an image batch (B, 3, H, W), ImageNet-normalised, to logits (B, 1, H, W)."""

    def __init__(self, backbone: str = "swin_v1_t"):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {sorted(BACKBONES)}, got {backbone!r}")
        embed_dim, depths, heads, window, channels = BACKBONES[backbone]
        self.bb = SwinTransformer(embed_dim, depths, heads, window)
        # the three finest encoder scales are resampled onto the coarsest and joined to it
        cxt = sum(channels[1:])
        self.squeeze_module = nn.Sequential(BasicDecBlk(channels[0] + cxt, channels[0]))
        self.decoder = Decoder(channels)

    def forward(self, x):
        x1, x2, x3, x4 = self.bb(x)
        half = self.bb(
            F.interpolate(
                x, size=(x.shape[2] // 2, x.shape[3] // 2), mode="bilinear", align_corners=True
            )
        )
        x1, x2, x3, x4 = (
            torch.cat([a, _up(b, a)], dim=1) for a, b in zip((x1, x2, x3, x4), half, strict=True)
        )
        x4 = torch.cat((_up(x1, x4), _up(x2, x4), _up(x3, x4), x4), dim=1)
        return self.decoder(x, x1, x2, x3, self.squeeze_module(x4))


# ---------------------------------------------------------------------------
# Building and loading
# ---------------------------------------------------------------------------


def build(backbone: str = "swin_v1_t") -> BiRefNet:
    """The network on the ``meta`` device: no memory, no initialisation, no network."""
    with torch.device("meta"):
        return BiRefNet(backbone).eval()


def load_weights(model: BiRefNet, state: dict, device, dtype) -> BiRefNet:
    """Fill ``model`` from ``state`` (a safetensors state dict), on ``device`` as ``dtype``.

    ``strict``: a missing or unexpected key raises. Floating tensors are cast to ``dtype`` one at a
    time on the way to the device, so no second copy of the whole model is made.
    """
    moved = {
        key: value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device)
        for key, value in state.items()
    }
    model.load_state_dict(moved, strict=True, assign=True)
    return model.eval()


def deform_conv_probe(device, dtype) -> None:
    """Run one tiny ``deform_conv2d`` on ``device``; raises when the device has no kernel for it.

    Not every torchvision build runs it on every accelerator (the Apple one only from 0.23), and a
    model that fails halfway through a clip is worse than one that says so at load.
    """
    x = torch.zeros(1, 8, 16, 16, device=device, dtype=dtype)
    offset = torch.zeros(1, 18, 16, 16, device=device, dtype=dtype)
    mask = torch.ones(1, 9, 16, 16, device=device, dtype=dtype)
    weight = torch.zeros(8, 8, 3, 3, device=device, dtype=dtype)
    with torch.inference_mode():
        deform_conv2d(x, offset, weight, padding=1, mask=mask)
