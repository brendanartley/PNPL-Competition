from ._base import cfg

from types import SimpleNamespace

# General
cfg.dataset_type= "seq1d"
cfg.batch_size= 16
cfg.train_steps= 1000
cfg.compile= False
cfg.epochs= 100

# Model
cfg.model_type = "tst1d"
cfg.n_classes= 1
cfg.seq_len= 2048  # Try increase later on (2048 | 4096)

# Encoder
encoder_cfg= SimpleNamespace()
encoder_cfg.in_channels = 306
encoder_cfg.head_dim = 24
encoder_cfg.depth = 32
encoder_cfg.heads = 4
encoder_cfg.stem= "waveblock"
encoder_cfg.mlp_ratio = 1
cfg.encoder_cfg= encoder_cfg

# Loss
cfg.loss_type= "src.losses.SmoothBCE"
loss_cfg= SimpleNamespace()
loss_cfg.smooth= 1e-3
cfg.loss_cfg= loss_cfg