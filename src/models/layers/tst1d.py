import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .wavenet1d import WaveBlock

class RoPEAttention(nn.Module):
    def __init__(self, head_dim=64, heads=8):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.dim = head_dim * heads  # Now dim scales with heads
        
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=False)
        self.out = nn.Linear(self.dim, self.dim)

    def apply_rope(self, x):
        B, H, L, D = x.shape
        pos = torch.arange(L, device=x.device).float()
        
        # Create rotation frequencies
        freqs = 1.0 / (10000 ** (torch.arange(0, D, 2, device=x.device).float() / D))
        pos_freqs = pos[:, None] * freqs[None, :]
        
        # Apply rotation
        cos_pos = torch.cos(pos_freqs)
        sin_pos = torch.sin(pos_freqs)
        
        x_even = x[..., ::2]
        x_odd = x[..., 1::2]
        
        rotated_even = x_even * cos_pos - x_odd * sin_pos
        rotated_odd = x_even * sin_pos + x_odd * cos_pos
        
        rotated = torch.stack([rotated_even, rotated_odd], dim=-1).flatten(-2)
        return rotated
        
    def forward(self, x):
        B, L, D = x.shape
        qkv = self.qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.view(B, L, self.heads, self.head_dim).transpose(1, 2), qkv)
        
        # Apply RoPE
        q = self.apply_rope(q)
        k = self.apply_rope(k)
        
        # Fused attention
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(B, L, D)

        return self.out(out)

class TransformerBlock(nn.Module):
    def __init__(self, head_dim=64, heads=8, mlp_ratio=4):
        super().__init__()
        self.attn = RoPEAttention(head_dim, heads)
        dim = head_dim * heads
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim)
        )
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class TimeSeriesTransformer1d(nn.Module):
    def __init__(
        self, 
        in_channels, 
        n_classes = 1,
        head_dim = 32, 
        depth = 8, 
        heads = 8,
        stem = "linear",
        mlp_ratio = 2,
        ):
        super().__init__()
        self.emb_dim = head_dim * heads

        self.stem = stem
        if self.stem == "linear":
            self.input_proj = nn.Linear(in_channels, self.emb_dim)
        elif self.stem == "waveblock":
            self.input_proj = WaveBlock(
                in_channels = in_channels, 
                out_channels = self.emb_dim, 
                n = 5,
            )
        else:
            raise ValueError("stem: {} not implemented.".format(self.stem))

        self.blocks = nn.ModuleList([
            TransformerBlock(
                head_dim=head_dim, 
                heads=heads, 
                mlp_ratio=mlp_ratio,
                ) for _ in range(depth)
        ])

        self.output_proj = nn.Linear(self.emb_dim, n_classes)
        
    def forward(self, x):

        if self.stem == "linear":
            x = x.permute(0,2,1)
        
        x = self.input_proj(x)

        if self.stem == "waveblock":
            x = x.permute(0,2,1)
        
        for block in self.blocks:
            x = block(x)

        x = self.output_proj(x)
        x = x.permute(0,2,1)
        
        return x

if __name__ == "__main__":

    m = TimeSeriesTransformer(
        in_channels=10, 
        n_classes=5, 
        )
    m = m.cuda().eval()

    x = torch.randn(32, 10, 1024).cuda()
    with torch.no_grad():
        z = m(x)
    print(x.shape, z.shape)