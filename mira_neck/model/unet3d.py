"""3D U-Net used by the MIRA neck-level model.

Adapted from https://github.com/wolny/pytorch-3dunet (Wolny et al.).
"""

from __future__ import annotations

import torch
from torch import nn

from mira_neck.model.building_blocks import Decoder, DoubleConv, Encoder


def _feature_maps(init_channels: int, levels: int = 4) -> list[int]:
    return [init_channels * (2**k) for k in range(levels)]


class UNet3D(nn.Module):
    """Volumetric U-Net for multi-class neck-level segmentation."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,
        f_maps: int | list[int] = 16,
        layer_order: str = "gcr",
        num_groups: int = 4,
    ) -> None:
        super().__init__()

        if isinstance(f_maps, int):
            f_maps = _feature_maps(f_maps)

        encoders = []
        for i, out_features in enumerate(f_maps):
            in_features = in_channels if i == 0 else f_maps[i - 1]
            encoders.append(
                Encoder(
                    in_features,
                    out_features,
                    apply_pooling=i > 0,
                    basic_module=DoubleConv,
                    conv_layer_order=layer_order,
                    num_groups=num_groups,
                )
            )
        self.encoders = nn.ModuleList(encoders)

        decoders = []
        reversed_maps = list(reversed(f_maps))
        for i in range(len(reversed_maps) - 1):
            in_features = reversed_maps[i] + reversed_maps[i + 1]
            out_features = reversed_maps[i + 1]
            decoders.append(
                Decoder(
                    in_features,
                    out_features,
                    basic_module=DoubleConv,
                    conv_layer_order=layer_order,
                    num_groups=num_groups,
                )
            )
        self.decoders = nn.ModuleList(decoders)
        self.final_conv = nn.Conv3d(f_maps[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() < 5:
            x = x.unsqueeze(0)

        encoder_features = []
        for encoder in self.encoders:
            x = encoder(x)
            encoder_features.insert(0, x)
        encoder_features = encoder_features[1:]

        # Pop skips as they are consumed so full-resolution features are freed early.
        for decoder in self.decoders:
            x = decoder(encoder_features.pop(0), x)

        return self.final_conv(x)
