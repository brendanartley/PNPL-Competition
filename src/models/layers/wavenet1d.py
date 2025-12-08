"""
WaveNet: A Generative Model for Raw Audio

Paper: https://arxiv.org/abs/1609.03499
"""

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

class Gudermannian(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 2 * torch.atan(torch.tanh(x/2))

class WaveBlock(nn.Module):
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        n: int, 
        act1: str = "mish",
        act2: str = "softsign",
        act3: str = "gudermannian",
        kernel_size: int = 3, 
        downsample: int = None,
    ):
        super().__init__()
        self.dilation_rates = [2**i for i in range(n)]
        self.out_channels = out_channels
        
        # Activations
        self.act1_name = act1
        self.act2_name = act2
        self.act3_name = act3
        self.act1 = self._get_activation(act1)
        self.act2 = self._get_activation(act2)
        self.act3 = self._get_activation(act3)
        
        # Input conv
        self.conv1x1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, padding=0)

        # Dilated + residual convs
        d1convs = []
        d2convs = []
        d3convs = []
        rconvs = []
        
        for d in self.dilation_rates:
            p = int((d * (kernel_size - 1)) / 2)

            d1convs.append(nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=p, dilation=d))
            d2convs.append(nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=p, dilation=d))
            d3convs.append(nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=p, dilation=d))
            rconvs.append(nn.Conv1d(out_channels, out_channels, kernel_size=1, padding=0))

        self.d1convs= nn.ModuleList(d1convs)
        self.d2convs= nn.ModuleList(d2convs)
        self.d3convs= nn.ModuleList(d3convs)
        self.rconvs= nn.ModuleList(rconvs)

        # Downsample
        if downsample: 
            self.ds_conv = nn.Conv1d(out_channels, out_channels, kernel_size=downsample, 
                                   stride=downsample, padding=0)
        else:
            self.ds_conv = None

        self.apply(self.init_weights)

        # For random dropout
        self.register_buffer("random_dropout", torch.tensor(0.3), persistent=False)

    def _get_activation(self, name):
        if hasattr(torch, name):
            return getattr(torch, name)
        elif hasattr(F, name):
            return getattr(F, name)
        elif name == 'mish':
            return lambda x: x * torch.tanh(F.softplus(x))
        elif name == 'swish':
            return F.silu
        elif name == 'gudermannian':
            return Gudermannian()
        else:
            raise ValueError(f"Unknown activation: {name}")

    def _get_init_method(self, act_name):
        if act_name in ['relu', 'leaky_relu']:
            return lambda w: nn.init.kaiming_uniform_(w, nonlinearity=act_name)
        elif act_name in ['mish', 'swish', 'gelu']:
            return lambda w: nn.init.kaiming_uniform_(w, nonlinearity='relu')
        else:
            return lambda w: nn.init.xavier_uniform_(w)

    def init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            if getattr(m, 'kernel_size', [None])[0] == 1:
                # 1x1 convs: Xavier uniform (linear transformation)
                nn.init.xavier_uniform_(m.weight)
            else:
                # Dilated convs: targeted initialization based on which activation
                if m in self.d1convs:
                    init_fn = self._get_init_method(self.act1_name)
                elif m in self.d2convs:
                    init_fn = self._get_init_method(self.act2_name)
                elif m in self.d3convs:
                    init_fn = self._get_init_method(self.act3_name)
                else:
                    init_fn = lambda w: nn.init.xavier_uniform_(w)
                
                init_fn(m.weight)
            
            # Initialize bias to zero
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        
    def forward(self, x):

        # Original
        x = self.conv1x1(x)
        residual = x
        for dc1, dc2, dc3, rconv in zip(self.d1convs, self.d2convs, self.d3convs, self.rconvs):
            x = self.act1(dc1(x)) + self.act2(dc2(x)) + self.act3(dc3(x))
            x = rconv(x)
            x = x + residual
        if self.ds_conv:
            x = self.ds_conv(x)
        
        return x


class WaveNetEncoder1d(nn.Module):
    def __init__(
        self,
        depth: int,
        in_channels: int,
        out_channels: int,
        dilation: int,
        kernel_size: int = 3,
        ds_factor: int = None,
        act1: str = "mish",
        act2: str = "softsign",
        act3: str = "gudermannian",
    ):
        super().__init__()
        if depth%2 != 1:
            raise ValueError(f"depth must be odd. '{depth}' invalid")

        # Channels
        in_chans= list(np.linspace(in_channels, out_channels, depth).astype(int))
        out_chans= in_chans[1:] + [out_channels]
        dil_rates= list(np.linspace(dilation, 1, depth).astype(int))

        # Create blocks
        blocks = []
        for i in range(depth):
            blocks.append(
                WaveBlock(
                    in_channels= in_chans[i], 
                    out_channels= out_chans[i], 
                    kernel_size= kernel_size,
                    n= dil_rates[i], 
                    downsample= ds_factor if i == depth-1 else None,
                    act1 = act1,
                    act2 = act2,
                    act3 = act3,
                )
            )

        self.wave_blocks = nn.ModuleList(blocks)

    def forward(self, x):
        for wb in self.wave_blocks:
            x = wb(x)
        return x

if __name__ == "__main__":
    from src.configs.wavenet1d import cfg

    cfg= cfg.encoder_cfg

    x= torch.rand(1,306,2048)
    m= WaveNetEncoder1d(**vars(cfg))
    print(x.shape)
    z= m(x)
    print(z.shape)