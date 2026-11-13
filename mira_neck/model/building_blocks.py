"""Building blocks for the 3D U-Net (adapted from pytorch-3dunet / Wolny)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def conv3d(in_channels: int, out_channels: int, kernel_size: int, bias: bool, padding: int = 1) -> nn.Conv3d:
    return nn.Conv3d(in_channels, out_channels, kernel_size, padding=padding, bias=bias)


def create_conv(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    order: str,
    num_groups: int,
    padding: int = 1,
) -> list[tuple[str, nn.Module]]:
    """Build an ordered list of (name, module) for a single conv unit."""
    if "c" not in order:
        raise ValueError("Conv layer ('c') must be present in order")
    if order[0] in "rle":
        raise ValueError("Non-linearity cannot be the first operation in the layer")

    modules: list[tuple[str, nn.Module]] = []
    for i, char in enumerate(order):
        if char == "r":
            modules.append(("ReLU", nn.ReLU(inplace=True)))
        elif char == "l":
            modules.append(("LeakyReLU", nn.LeakyReLU(negative_slope=0.1, inplace=True)))
        elif char == "e":
            modules.append(("ELU", nn.ELU(inplace=True)))
        elif char == "c":
            bias = "g" not in order and "b" not in order
            modules.append(("conv", conv3d(in_channels, out_channels, kernel_size, bias, padding=padding)))
        elif char == "g":
            num_channels = in_channels if i < order.index("c") else out_channels
            groups = 1 if num_channels < num_groups else num_groups
            if num_channels % groups != 0:
                raise ValueError(
                    f"num_channels={num_channels} must be divisible by num_groups={groups}"
                )
            modules.append(("groupnorm", nn.GroupNorm(num_groups=groups, num_channels=num_channels)))
        elif char == "b":
            channels = in_channels if i < order.index("c") else out_channels
            modules.append(("batchnorm", nn.BatchNorm3d(channels)))
        else:
            raise ValueError(f"Unsupported layer type '{char}'. Expected one of b/g/r/l/e/c")
    return modules


class SingleConv(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        order: str = "crg",
        num_groups: int = 8,
        padding: int = 1,
    ) -> None:
        super().__init__()
        for name, module in create_conv(
            in_channels, out_channels, kernel_size, order, num_groups, padding=padding
        ):
            self.add_module(name, module)


class DoubleConv(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        encoder: bool,
        kernel_size: int = 3,
        order: str = "crg",
        num_groups: int = 8,
    ) -> None:
        super().__init__()
        if encoder:
            conv1_in = in_channels
            conv1_out = max(out_channels // 2, in_channels)
            conv2_in, conv2_out = conv1_out, out_channels
        else:
            conv1_in, conv1_out = in_channels, out_channels
            conv2_in, conv2_out = out_channels, out_channels

        self.add_module("SingleConv1", SingleConv(conv1_in, conv1_out, kernel_size, order, num_groups))
        self.add_module("SingleConv2", SingleConv(conv2_in, conv2_out, kernel_size, order, num_groups))


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        conv_kernel_size: int = 3,
        apply_pooling: bool = True,
        pool_kernel_size: tuple[int, int, int] = (2, 2, 2),
        pool_type: str = "max",
        basic_module: type[nn.Module] = DoubleConv,
        conv_layer_order: str = "crg",
        num_groups: int = 8,
    ) -> None:
        super().__init__()
        if pool_type not in {"max", "avg"}:
            raise ValueError("pool_type must be 'max' or 'avg'")

        if apply_pooling:
            pool_cls = nn.MaxPool3d if pool_type == "max" else nn.AvgPool3d
            self.pooling: nn.Module | None = pool_cls(kernel_size=pool_kernel_size)
        else:
            self.pooling = None

        self.basic_module = basic_module(
            in_channels,
            out_channels,
            encoder=True,
            kernel_size=conv_kernel_size,
            order=conv_layer_order,
            num_groups=num_groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pooling is not None:
            x = self.pooling(x)
        return self.basic_module(x)


class Decoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        scale_factor: tuple[int, int, int] = (2, 2, 2),
        basic_module: type[nn.Module] = DoubleConv,
        conv_layer_order: str = "crg",
        num_groups: int = 8,
    ) -> None:
        super().__init__()
        # DoubleConv path uses nearest-neighbor upsample + concatenation.
        self.upsample: nn.Module | None = None
        self.basic_module = basic_module(
            in_channels,
            out_channels,
            encoder=False,
            kernel_size=kernel_size,
            order=conv_layer_order,
            num_groups=num_groups,
        )

    def forward(self, encoder_features: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=encoder_features.size()[2:], mode="nearest")
        x = torch.cat((encoder_features, x), dim=1)
        return self.basic_module(x)
