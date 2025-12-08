from types import SimpleNamespace
import os
import torch
import socket
os.environ['NO_ALBUMENTATIONS_UPDATE']= "1"

# General
cfg = SimpleNamespace(**{})
cfg.hostname = socket.gethostname()
cfg.device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg.weights_path= ""
cfg.save_weights= False
cfg.fast_dev_run= False
cfg.train_script= "train"
cfg.train= True
cfg.val= True
cfg.seed= -1
cfg.fold= 0
cfg.epochs= 80
cfg.scaler= "robust"
cfg.window_std= 6

# Logger
cfg.logger= None
cfg.logging_steps= 100
logger_cfg= SimpleNamespace()
logger_cfg.project = "pnpl"
logger_cfg.name = None
logger_cfg.notes = None
cfg.logger_cfg= logger_cfg

# Optimizer
cfg.optimizer = "torch.optim.AdamW"
optimizer_cfg= SimpleNamespace()
optimizer_cfg.lr = 1e-4
optimizer_cfg.weight_decay = 0.0
optimizer_cfg.fused = True
optimizer_cfg.betas = (0.9, 0.95)
cfg.optimizer_cfg= optimizer_cfg

# Scheduler
cfg.scheduler = "torch.optim.lr_scheduler.LinearLR"
scheduler_cfg= SimpleNamespace()
scheduler_cfg.start_factor= 1.0
scheduler_cfg.total_iters= 0
cfg.scheduler_cfg= scheduler_cfg

# Other
cfg.compile = True
cfg.channels_last = False
cfg.allow_tf32 = True
cfg.mixed_precision= True
cfg.use_checkpoint= False
cfg.ema= True
cfg.ema_decay= 0.99
cfg.grad_accumulation= 1
cfg.track_grad_norm= False
cfg.grad_clip= 1.0
cfg.grad_norm_type= 2

# Dataset/Dataloader
cfg.num_workers=8
cfg.data_sample= 0
cfg.batch_size= 32
cfg.batch_size_val= 1

# Augs
cfg.noise_factor= 0.3
cfg.drop_p= 0.0
cfg.stretch_p = 0.0
cfg.stretch_min = 0.0
cfg.stretch_max = 0.0
cfg.mixup_p= 1.0
cfg.mixup_beta= 4.0
cfg.train_aug = True
cfg.val_aug = None