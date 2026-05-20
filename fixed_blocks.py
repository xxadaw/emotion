from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


def choose_group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        mask.floor_()
        return x.div(keep_prob) * mask


class _GradReverseFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lam * grad_out, None


class GradientReversal(nn.Module):
    def __init__(self, lam: float = 1.0):
        super().__init__()
        self.lam = float(lam)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradReverseFn.apply(x, self.lam)


class GRN1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=2, keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class ConvNormAct1d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        act: bool = True,
    ):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        layers: list[nn.Module] = [
            nn.Conv1d(
                in_ch,
                out_ch,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.GroupNorm(choose_group_count(out_ch), out_ch),
        ]
        if act:
            layers.append(nn.GELU())
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ChannelGate1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _ = x.shape
        weight = self.fc(self.pool(x).view(batch_size, channels)).view(batch_size, channels, 1)
        return x * weight


class OmniScaleTemporalMixer1d(nn.Module):
    def __init__(self, channels: int, kernels: tuple[int, ...], dilations: tuple[int, ...]):
        super().__init__()
        if len(kernels) != len(dilations):
            raise ValueError("kernels and dilations must have the same length")
        self.branches = nn.ModuleList(
            [
                ConvNormAct1d(channels, channels, kernel_size=kernel, dilation=dilation, groups=channels)
                for kernel, dilation in zip(kernels, dilations)
            ]
        )
        self.fuse = ConvNormAct1d(channels * len(kernels), channels, kernel_size=1)
        self.gate = ChannelGate1d(channels, reduction=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.gate(self.fuse(x))


class OSTSConvNeXtBlock1d(nn.Module):
    def __init__(
        self,
        channels: int,
        kernels: tuple[int, ...],
        dilations: tuple[int, ...],
        dropout: float,
        drop_path: float,
    ):
        super().__init__()
        self.norm1 = nn.GroupNorm(choose_group_count(channels), channels)
        self.mixer = OmniScaleTemporalMixer1d(channels, kernels=kernels, dilations=dilations)
        self.norm2 = nn.GroupNorm(choose_group_count(channels), channels)
        self.ffn = nn.Sequential(
            nn.Conv1d(channels, channels * 4, kernel_size=1, bias=False),
            nn.GELU(),
            GRN1d(channels * 4),
            nn.Dropout(dropout),
            nn.Conv1d(channels * 4, channels, kernel_size=1, bias=False),
            nn.Dropout(dropout),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.mixer(self.norm1(x)))
        x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x


class DepthwiseConvModule1d(nn.Module):
    def __init__(self, dim: int, kernel_size: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pw_in = nn.Conv1d(dim, dim * 2, kernel_size=1, bias=False)
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=False)
        self.pw_out = nn.Conv1d(dim, dim, kernel_size=1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        x = F.glu(self.pw_in(x), dim=1)
        x = self.dw(x)
        x = self.pw_out(x)
        return residual + self.drop(x)


class LightConformer1d(nn.Module):
    def __init__(self, dim: int, heads: int, ff_dim: int, conv_kernel: int, dropout: float, drop_path: float):
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.conv = DepthwiseConvModule1d(dim, kernel_size=conv_kernel, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        attn_in = self.attn_norm(xt)
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
        xt = xt + self.drop_path(self.attn_drop(attn_out))
        x = self.conv(xt.transpose(1, 2))
        xt = x.transpose(1, 2)
        xt = xt + self.drop_path(self.ffn(self.ffn_norm(xt)))
        return xt.transpose(1, 2)


class AttentiveStatsPooling(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        hidden = max(channels // 2, 32)
        self.score = nn.Sequential(
            nn.Conv1d(channels * 3, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        steps = x.size(-1)
        mean = x.mean(dim=2, keepdim=True).expand(-1, -1, steps)
        std = torch.sqrt(x.var(dim=2, keepdim=True, unbiased=False).clamp(min=1e-4)).expand(-1, -1, steps)
        weight = torch.softmax(self.score(torch.cat([x, mean, std], dim=1)), dim=2)
        pooled_mean = torch.sum(x * weight, dim=2)
        pooled_var = torch.sum(weight * (x - pooled_mean.unsqueeze(2)) ** 2, dim=2)
        pooled_std = torch.sqrt(pooled_var.clamp(min=1e-4))
        return torch.cat([pooled_mean, pooled_std], dim=1)


class GRN2d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class SSN(nn.Module):
    def __init__(self, num_subbands: int, channels: int):
        super().__init__()
        self.num_subbands = int(num_subbands)
        self.norm = nn.InstanceNorm2d(channels * num_subbands, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, freq_bins, steps = x.shape
        trim = freq_bins - (freq_bins % self.num_subbands)
        if trim == 0:
            return x
        main = x[:, :, :trim, :]
        main = main.reshape(batch_size, channels * self.num_subbands, trim // self.num_subbands, steps)
        main = self.norm(main)
        main = main.reshape(batch_size, channels, trim, steps)
        if trim == freq_bins:
            return main
        tail = x[:, :, trim:, :]
        tail = (tail - tail.mean(dim=(2, 3), keepdim=True)) / (tail.std(dim=(2, 3), keepdim=True) + 1e-5)
        return torch.cat([main, tail], dim=2)


class ConvNeXt2DBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        expansion: int = 4,
        dropout: float = 0.2,
        drop_path: float = 0.0,
    ):
        super().__init__()
        groups = choose_group_count(channels)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.dw_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        )
        self.norm2 = nn.GroupNorm(groups, channels)
        hidden = channels * expansion
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            GRN2d(hidden),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Dropout2d(dropout),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.dw_conv(self.norm1(x)))
        x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x


class ConvNeXt2DBlockAsym(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: tuple[int, int],
        expansion: int,
        dropout: float,
        drop_path: float,
    ):
        super().__init__()
        groups = choose_group_count(channels)
        freq_kernel, time_kernel = kernel_size
        self.norm1 = nn.GroupNorm(groups, channels)
        self.dw_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=(freq_kernel, time_kernel),
            padding=(freq_kernel // 2, time_kernel // 2),
            groups=channels,
            bias=False,
        )
        self.norm2 = nn.GroupNorm(groups, channels)
        hidden = channels * expansion
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            GRN2d(hidden),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Dropout2d(dropout),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.dw_conv(self.norm1(x)))
        x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x


class FreqDownsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1))
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(choose_group_count(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pool(x))


class FreqOnlyAvgDownsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(choose_group_count(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(2) % 2:
            x = x[:, :, :-1, :]
        x = F.avg_pool2d(x, kernel_size=(2, 1), stride=(2, 1))
        return self.proj(x)


class PatchMergeDownsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch * 2, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(choose_group_count(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trim = x.size(2) - (x.size(2) % 2)
        if trim != x.size(2):
            x = x[:, :, :trim, :]
        even = x[:, :, 0::2, :]
        odd = x[:, :, 1::2, :]
        return self.proj(torch.cat([even, odd], dim=1))


class FreqPatchTimeAvgDownsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pad_time: bool = False):
        super().__init__()
        self.pad_time = bool(pad_time)
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch * 2, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(choose_group_count(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(2) % 2:
            x = x[:, :, :-1, :]
        even = x[:, :, 0::2, :]
        odd = x[:, :, 1::2, :]
        x = torch.cat([even, odd], dim=1)
        if x.size(3) % 2:
            x = torch.cat([x, x[:, :, :, -1:]], dim=3) if self.pad_time else x[:, :, :, :-1]
        x = F.avg_pool2d(x, kernel_size=(1, 2), stride=(1, 2))
        return self.proj(x)


class FreqProject(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(choose_group_count(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FreqTemporalBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        freq_bins: int,
        heads: int = 2,
        time_kernel: int = 15,
        expansion: int = 3,
        dropout: float = 0.2,
        drop_path: float = 0.0,
    ):
        super().__init__()
        groups = choose_group_count(channels)
        self.freq_norm = nn.LayerNorm(channels)
        self.freq_attn = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.freq_pos = nn.Parameter(torch.zeros(1, freq_bins, channels))
        self.freq_drop = DropPath(drop_path)
        self.time_norm = nn.GroupNorm(groups, channels)
        self.time_dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, time_kernel),
            padding=(0, time_kernel // 2),
            groups=channels,
            bias=False,
        )
        self.time_drop = DropPath(drop_path)
        self.ffn_norm = nn.GroupNorm(groups, channels)
        hidden = channels * expansion
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            GRN2d(hidden),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Dropout2d(dropout),
        )
        self.ffn_drop = DropPath(drop_path)
        nn.init.trunc_normal_(self.freq_pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, freq_bins, steps = x.shape
        xt = x.permute(0, 3, 2, 1).reshape(batch_size * steps, freq_bins, channels)
        xt = self.freq_norm(xt) + self.freq_pos[:, :freq_bins].to(device=xt.device, dtype=xt.dtype)
        attn_out, _ = self.freq_attn(xt, xt, xt, need_weights=False)
        attn_out = attn_out.reshape(batch_size, steps, freq_bins, channels).permute(0, 3, 2, 1)
        x = x + self.freq_drop(attn_out)
        x = x + self.time_drop(self.time_dw(self.time_norm(x)))
        x = x + self.ffn_drop(self.ffn(self.ffn_norm(x)))
        return x


class AxialBlock2d(nn.Module):
    def __init__(
        self,
        channels: int,
        freq_bins: int,
        time_steps: int,
        heads: int,
        expansion: int,
        dropout: float,
        drop_path: float,
    ):
        super().__init__()
        groups = choose_group_count(channels)
        self.freq_norm = nn.LayerNorm(channels)
        self.freq_pos = nn.Parameter(torch.zeros(1, freq_bins, channels))
        self.freq_attn = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.freq_drop = DropPath(drop_path)
        self.time_norm = nn.LayerNorm(channels)
        self.time_pos = nn.Parameter(torch.zeros(1, time_steps, channels))
        self.time_attn = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.time_drop = DropPath(drop_path)
        self.ffn_norm = nn.GroupNorm(groups, channels)
        hidden = channels * expansion
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            GRN2d(hidden),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Dropout2d(dropout),
        )
        self.ffn_drop = DropPath(drop_path)
        nn.init.trunc_normal_(self.freq_pos, std=0.02)
        nn.init.trunc_normal_(self.time_pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, freq_bins, steps = x.shape
        xf = x.permute(0, 3, 2, 1).reshape(batch_size * steps, freq_bins, channels)
        xf = self.freq_norm(xf) + self.freq_pos[:, :freq_bins].to(device=xf.device, dtype=xf.dtype)
        yf, _ = self.freq_attn(xf, xf, xf, need_weights=False)
        x = x + self.freq_drop(yf.reshape(batch_size, steps, freq_bins, channels).permute(0, 3, 2, 1))

        xt = x.permute(0, 2, 3, 1).reshape(batch_size * freq_bins, steps, channels)
        xt = self.time_norm(xt) + self.time_pos[:, :steps].to(device=xt.device, dtype=xt.dtype)
        yt, _ = self.time_attn(xt, xt, xt, need_weights=False)
        x = x + self.time_drop(yt.reshape(batch_size, freq_bins, steps, channels).permute(0, 3, 1, 2))
        x = x + self.ffn_drop(self.ffn(self.ffn_norm(x)))
        return x


class CrossScaleRefineBlock(nn.Module):
    def __init__(self, dim: int, dropout: float, drop_path: float):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.GroupNorm(choose_group_count(dim), dim),
            nn.GELU(),
        )
        self.dw = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.GroupNorm(choose_group_count(dim), dim),
            nn.GELU(),
        )
        self.out = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.Dropout2d(dropout),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, high: torch.Tensor, low: torch.Tensor) -> torch.Tensor:
        delta = self.pre(torch.cat([high, low], dim=1))
        delta = self.dw(delta)
        return high + self.drop_path(self.out(delta))


class LateBandBridge(nn.Module):
    def __init__(self, channels: int, freq_bins: int, band_tokens: int, out_ch: int):
        super().__init__()
        self.band_tokenizer = nn.Sequential(
            nn.Conv2d(channels, channels * band_tokens, kernel_size=(freq_bins, 1), groups=channels, bias=False),
            nn.GroupNorm(choose_group_count(channels * band_tokens), channels * band_tokens),
            nn.GELU(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv1d(channels * band_tokens, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(choose_group_count(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.band_tokenizer(x).squeeze(2))
