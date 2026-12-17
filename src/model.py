"""Configurable 3D U-Net.

    E1  plain U-Net: plain blocks, max-pool
    E2  residual U-Net: residual blocks, strided convolutions
    E3  E2 + attention gates on the skips
    E4  CR3D-UNet = Channel-Recalibrated Residual 3D U-Net: residual blocks + squeeze-excitation
        (channel recalibration) + deep supervision + bottleneck dropout

InstanceNorm and LeakyReLU everywhere, Kaiming initialisation, no pretrained weights.
The network returns logits; deep-supervision outputs are only returned in training mode.
"""
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn


def norm(channels):
    return nn.InstanceNorm3d(channels, affine=True)


def act():
    return nn.LeakyReLU(0.01, inplace=True)


class SqueezeExcitation3D(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.excitation = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Conv3d(channels, hidden, 1), nn.ReLU(inplace=True),
                                        nn.Conv3d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.excitation(x)


class PlainBlock(nn.Module):
    """(conv -> norm -> act) x 2."""

    def __init__(self, cin, cout, stride=1, se=False):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv3d(cin, cout, 3, stride, 1, bias=False), norm(cout), act(),
                                    nn.Conv3d(cout, cout, 3, 1, 1, bias=False), norm(cout), act())
        self.se = SqueezeExcitation3D(cout) if se else nn.Identity()

    def forward(self, x):
        return self.se(self.layers(x))


class ResidualBlock(nn.Module):
    """act(norm(conv(act(norm(conv(x))))) [* SE] + shortcut(x))."""

    def __init__(self, cin, cout, stride=1, se=False):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False)
        self.norm1 = norm(cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False)
        self.norm2 = norm(cout)
        self.se = SqueezeExcitation3D(cout) if se else nn.Identity()
        if cin != cout or stride != 1:
            self.shortcut = nn.Sequential(nn.Conv3d(cin, cout, 1, stride, bias=False), norm(cout))
        else:
            self.shortcut = nn.Identity()
        self.activation = act()

    def forward(self, x):
        y = self.activation(self.norm1(self.conv1(x)))
        y = self.se(self.norm2(self.conv2(y)))
        return self.activation(y + self.shortcut(x))


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al. 2018)."""

    def __init__(self, skip_channels, gate_channels, hidden):
        super().__init__()
        self.skip_projection = nn.Conv3d(skip_channels, hidden, 1, bias=False)
        self.gate_projection = nn.Conv3d(gate_channels, hidden, 1)
        self.attention_coefficients = nn.Sequential(nn.ReLU(inplace=True), nn.Conv3d(hidden, 1, 1), nn.Sigmoid())

    def forward(self, skip, gate):
        return skip * self.attention_coefficients(self.skip_projection(skip) + self.gate_projection(gate))


@dataclass
class ModelConfig:
    in_channels: int = 1
    channels: Sequence[int] = (16, 32, 64, 128, 256)
    block: str = "residual"      # plain | residual
    down: str = "strided"        # maxpool | strided
    se: bool = True
    attention: bool = False
    deep_supervision: bool = True
    dropout: float = 0.1

    @staticmethod
    def from_config(section):
        known = ModelConfig.__dataclass_fields__
        return ModelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in section.items() if k in known})


class UNet3D(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        ch = list(config.channels)
        Block = ResidualBlock if config.block == "residual" else PlainBlock
        if config.down not in ("maxpool", "strided"):
            raise ValueError(f"unknown down-sampling {config.down!r}")

        self.encoders = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        for level in range(len(ch)):
            cin = config.in_channels if level == 0 else ch[level - 1]
            if level == 0 or config.down == "strided":
                self.downsamplers.append(nn.Identity())
                self.encoders.append(Block(cin, ch[level], 1 if level == 0 else 2, config.se))
            else:
                self.downsamplers.append(nn.MaxPool3d(2))
                self.encoders.append(Block(cin, ch[level], 1, config.se))
        self.bottleneck_dropout = nn.Dropout3d(config.dropout) if config.dropout > 0 else nn.Identity()

        self.upsamplers = nn.ModuleList()
        self.attention_gates = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for level in range(len(ch) - 2, -1, -1):
            self.upsamplers.append(nn.ConvTranspose3d(ch[level + 1], ch[level], 2, 2, bias=False))
            self.attention_gates.append(AttentionGate(ch[level], ch[level], max(4, ch[level] // 2))
                                        if config.attention else nn.Identity())
            self.decoders.append(Block(2 * ch[level], ch[level], 1, config.se))
        self.head = nn.Conv3d(ch[0], 1, 1)
        # extra heads at 1/2 and 1/4 resolution
        self.deep_supervision_heads = (nn.ModuleList([nn.Conv3d(ch[level], 1, 1) for level in (1, 2)])
                                       if config.deep_supervision and len(ch) >= 4 else None)

        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, a=0.01, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @property
    def total_stride(self):
        return 2 ** (len(self.encoders) - 1)

    def forward(self, x):
        skips = []
        for down, enc in zip(self.downsamplers, self.encoders):
            x = enc(down(x))
            skips.append(x)
        x = self.bottleneck_dropout(skips.pop())

        aux = {}
        for i, (up, gate, dec) in enumerate(zip(self.upsamplers, self.attention_gates, self.decoders)):
            x = up(x)
            skip = skips.pop()
            if isinstance(gate, AttentionGate):
                skip = gate(skip, x)
            x = torch.cat([x, skip], dim=1)
            del skip  # the copies are no longer needed: lower peak memory at full resolution
            x = dec(x)
            level = len(self.decoders) - 1 - i
            if self.deep_supervision_heads is not None and self.training and level in (1, 2):
                aux[level] = self.deep_supervision_heads[level - 1](x)

        logits = self.head(x)
        if self.deep_supervision_heads is not None and self.training:
            return [logits, aux[1], aux[2]]
        return logits


def build_model(section):
    return UNet3D(ModelConfig.from_config(section))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint(path, device):
    """Returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["cfg"]["model"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


def describe_shapes(model, patch_shape):
    """Output shape of every encoder and decoder stage, for the training log."""
    lines, hooks = [], []

    def hook(name):
        return lambda _m, _i, out: lines.append(f"{name:<12s} {tuple(out.shape)}")

    n_enc, n_dec = len(model.encoders), len(model.decoders)
    for level, enc in enumerate(model.encoders):
        hooks.append(enc.register_forward_hook(hook(f"enc{level}" if level < n_enc - 1 else "bottleneck")))
    for i, dec in enumerate(model.decoders):
        hooks.append(dec.register_forward_hook(hook(f"dec{n_dec - 1 - i}")))
    hooks.append(model.head.register_forward_hook(hook("head")))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, model.config.in_channels, *patch_shape))
    for h in hooks:
        h.remove()
    return lines
