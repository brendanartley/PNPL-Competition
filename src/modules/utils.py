from copy import deepcopy
from importlib import import_module
import pickle

import torch
import torch.nn as nn


def get_logger(cfg):
    lcfg = vars(cfg.logger_cfg)
    name = cfg.logger or "NoLogger"

    # Logger
    modules = import_module("src.logger")
    c= getattr(modules, name)
    logger = c(cfg)

    return logger

def get_optimizer(model, cfg):
    ocfg = vars(cfg.optimizer_cfg)
    oname= cfg.optimizer or "torch.optim.AdamW"

    # Optimizer
    mname, cname = oname.rsplit(".", 1)
    modules = import_module(mname)
    c= getattr(modules, cname)
    optimizer = c(model.parameters(), **ocfg)

    return optimizer

def get_scheduler(optimizer, cfg, n_steps):
    if cfg.scheduler is None:
        return None

    # Scheduler-specific modifications
    mname, cname = cfg.scheduler.rsplit(".", 1)
    scfg= vars(cfg.scheduler_cfg)
    if cname == "CosineAnnealingLR":
        scfg["T_max"] = n_steps

    elif cname == "OneCycleLR":
        scfg["total_steps"] = n_steps

    elif cname == "ConstantCosineLR":
        scfg["total_steps"] = n_steps

    # Scheduler
    modules = import_module(mname)
    c= getattr(modules, cname)
    scheduler = c(optimizer, **scfg)

    return scheduler

def get_model(cfg, inference_mode: bool = False):

    # Build
    m = import_module(f"src.models.{cfg.model_type}").Net(
        cfg=cfg, 
        inference_mode=inference_mode,
        )

    # Load weights
    f= cfg.weights_path
    if f != "":
        state_dict = torch.load(f, map_location=cfg.device, weights_only=True)
        state_dict = {k.removeprefix("_orig_mod."):v for k,v in state_dict.items()}
        m.load_state_dict(state_dict, strict=True)

        if cfg.local_rank == 0:
            print("LOADED WEIGHTS:", f)

    return m