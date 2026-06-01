from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiasFreeLayerNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(var + 1e-5) * self.weight


class WithBiasLayerNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + 1e-5) * self.weight + self.bias


class LayerNorm2d(nn.Module):
    def __init__(self, dim: int, bias: bool = True) -> None:
        super().__init__()
        self.body = WithBiasLayerNorm(dim) if bias else BiasFreeLayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x = self.body(x)
        return x.reshape(b, h, w, c).permute(0, 3, 1, 2)


class FeedForward(nn.Module):
    def __init__(self, dim: int, expansion: float = 2.66, bias: bool = False) -> None:
        super().__init__()
        hidden = int(dim * expansion)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden * 2,
            hidden * 2,
            3,
            padding=1,
            groups=hidden * 2,
            bias=bias,
        )
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, bias: bool = False) -> None:
        super().__init__()
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim * 3,
            dim * 3,
            3,
            padding=1,
            groups=dim * 3,
            bias=bias,
        )
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        q = q.reshape(b, self.heads, c // self.heads, h * w)
        k = k.reshape(b, self.heads, c // self.heads, h * w)
        v = v.reshape(b, self.heads, c // self.heads, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.project_out(out)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        expansion: float = 2.66,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = Attention(dim, heads, bias)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = FeedForward(dim, expansion, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Lightweight NAFNet-style local refinement block."""

    def __init__(self, dim: int, expansion: int = 2, ffn_expansion: int = 2) -> None:
        super().__init__()
        dw_channels = dim * expansion
        ffn_channels = dim * ffn_expansion
        self.norm1 = LayerNorm2d(dim)
        self.conv1 = nn.Conv2d(dim, dw_channels, 1, bias=True)
        self.conv2 = nn.Conv2d(dw_channels, dw_channels, 3, padding=1, groups=dw_channels, bias=True)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channels // 2, dw_channels // 2, 1, bias=True),
        )
        self.conv3 = nn.Conv2d(dw_channels // 2, dim, 1, bias=True)
        self.norm2 = LayerNorm2d(dim)
        self.conv4 = nn.Conv2d(dim, ffn_channels, 1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channels // 2, dim, 1, bias=True)
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(self.norm1(x))
        y = self.conv2(y)
        y = self.sg(y)
        y = y * self.sca(y)
        y = self.conv3(y)
        x = x + y * self.beta

        y = self.conv4(self.norm2(x))
        y = self.sg(y)
        y = self.conv5(y)
        return x + y * self.gamma


class FrequencyModulation(nn.Module):
    """Feature modulation from local high-frequency statistics.

    The last layer is zero-initialized, so the module starts as an identity map.
    """

    def __init__(self, dim: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, dim // reduction)
        self.body = nn.Sequential(
            nn.Conv2d(dim * 2, hidden, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, dim * 2, 1, bias=True),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high = x - low
        stats = torch.cat(
            [
                F.adaptive_avg_pool2d(x, 1).expand_as(x),
                F.adaptive_avg_pool2d(high.abs(), 1).expand_as(x),
            ],
            dim=1,
        )
        gamma, beta = self.body(stats).chunk(2, dim=1)
        return x * (1.0 + gamma) + beta


class PromptGenBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        prompt_len: int = 5,
        prompt_size: int = 16,
    ) -> None:
        super().__init__()
        self.prompt_param = nn.Parameter(torch.randn(1, prompt_len, dim, prompt_size, prompt_size))
        self.linear = nn.Linear(dim, prompt_len)
        self.conv = nn.Conv2d(dim, dim, 3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        pooled = x.mean(dim=(2, 3))
        weights = self.linear(pooled).softmax(dim=1)
        prompt = weights.view(b, -1, 1, 1, 1) * self.prompt_param
        prompt = prompt.sum(dim=1)
        prompt = F.interpolate(prompt, size=(h, w), mode="bilinear", align_corners=False)
        return self.conv(prompt)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, inp_channels: int, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(inp_channels, dim, 3, stride=1, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


def make_blocks(dim: int, count: int, heads: int) -> nn.Sequential:
    return nn.Sequential(*[TransformerBlock(dim, heads) for _ in range(count)])


class PromptIR(nn.Module):
    """Compact PromptIR/Restormer model trained from scratch for HW4."""

    def __init__(
        self,
        inp_channels: int = 3,
        out_channels: int = 3,
        dim: int = 32,
        num_blocks: tuple[int, int, int, int] = (2, 2, 4, 4),
        heads: tuple[int, int, int, int] = (1, 2, 4, 8),
        multi_prompt: bool = False,
        freq_gate: bool = False,
        naf_refine_blocks: int = 0,
    ) -> None:
        super().__init__()
        self.multi_prompt = multi_prompt
        self.freq_gate = freq_gate
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.encoder_level1 = make_blocks(dim, num_blocks[0], heads[0])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = make_blocks(dim * 2, num_blocks[1], heads[1])
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = make_blocks(dim * 4, num_blocks[2], heads[2])
        self.down3_4 = Downsample(dim * 4)

        self.latent = make_blocks(dim * 8, num_blocks[3], heads[3])
        self.prompt = PromptGenBlock(dim * 8)
        self.prompt_fuse = nn.Conv2d(dim * 16, dim * 8, 1, bias=False)
        if freq_gate:
            self.freq1 = FrequencyModulation(dim)
            self.freq2 = FrequencyModulation(dim * 2)
            self.freq3 = FrequencyModulation(dim * 4)
            self.freq4 = FrequencyModulation(dim * 8)

        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=False)
        self.decoder_level3 = make_blocks(dim * 4, num_blocks[2], heads[2])
        if multi_prompt:
            self.prompt3 = PromptGenBlock(dim * 4)
            self.prompt3_scale = nn.Parameter(torch.zeros(1))

        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=False)
        self.decoder_level2 = make_blocks(dim * 2, num_blocks[1], heads[1])
        if multi_prompt:
            self.prompt2 = PromptGenBlock(dim * 2)
            self.prompt2_scale = nn.Parameter(torch.zeros(1))

        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = make_blocks(dim * 2, num_blocks[0], heads[0])
        self.refinement = make_blocks(dim * 2, 2, heads[0])
        self.naf_refinement = (
            nn.Sequential(*[NAFBlock(dim * 2) for _ in range(naf_refine_blocks)])
            if naf_refine_blocks > 0
            else nn.Identity()
        )
        self.output = nn.Conv2d(dim * 2, out_channels, 3, padding=1, bias=False)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        enc1 = self.encoder_level1(self.patch_embed(inp))
        if self.freq_gate:
            enc1 = self.freq1(enc1)
        enc2 = self.encoder_level2(self.down1_2(enc1))
        if self.freq_gate:
            enc2 = self.freq2(enc2)
        enc3 = self.encoder_level3(self.down2_3(enc2))
        if self.freq_gate:
            enc3 = self.freq3(enc3)

        latent = self.latent(self.down3_4(enc3))
        if self.freq_gate:
            latent = self.freq4(latent)
        latent = self.prompt_fuse(torch.cat([latent, self.prompt(latent)], dim=1))

        dec3 = self.up4_3(latent)
        dec3 = self.reduce_chan_level3(torch.cat([dec3, enc3], dim=1))
        dec3 = self.decoder_level3(dec3)
        if self.multi_prompt:
            dec3 = dec3 + self.prompt3_scale * self.prompt3(dec3)

        dec2 = self.up3_2(dec3)
        dec2 = self.reduce_chan_level2(torch.cat([dec2, enc2], dim=1))
        dec2 = self.decoder_level2(dec2)
        if self.multi_prompt:
            dec2 = dec2 + self.prompt2_scale * self.prompt2(dec2)

        dec1 = self.up2_1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.refinement(self.decoder_level1(dec1))
        dec1 = self.naf_refinement(dec1)

        return self.output(dec1) + inp
