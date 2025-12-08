from importlib import import_module

import torch
import numpy as np

def get_dataset(cfg, mode='train'):
    if mode == 'train':
        dataset = get_train_dataset(cfg)
    elif mode == 'val':
        dataset = get_val_dataset(cfg)
    else:
        pass
    return dataset

def get_train_dataset(cfg):
    dpath= f"src.data.{cfg.dataset_type}"
    ds = import_module(dpath).CustomDataset(cfg=cfg, mode="train")

    if cfg.data_sample > 0:
        ds= torch.utils.data.Subset(ds, np.arange(cfg.data_sample))
    elif cfg.fast_dev_run:
        ds= torch.utils.data.Subset(ds, np.arange(min(cfg.batch_size, len(ds))))
    return ds

def get_val_dataset(cfg):
    dpath= f"src.data.{cfg.dataset_type}"
    ds = import_module(dpath).CustomDataset(cfg=cfg, mode="val")
    
    if cfg.fast_dev_run == True:
        ds= torch.utils.data.Subset(ds, np.arange(min(cfg.batch_size, len(ds))))

    return ds

def get_dataloader(ds, cfg, mode='train', sampler=None):
    if mode == "train":
        sampler= sampler or torch.utils.data.RandomSampler(ds)
        batch_size= cfg.batch_size
        drop_last= True

    else:
        sampler = sampler or torch.utils.data.SequentialSampler(ds)
        batch_size = cfg.batch_size_val or cfg.batch_size
        drop_last= False

    dl = torch.utils.data.DataLoader(
        ds,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=cfg.num_workers,
        pin_memory= True,
        drop_last= drop_last,
        collate_fn= ds.collate_fn if hasattr(ds, "collate_fn") else None,
        persistent_workers= False,
        timeout=30,
    )
    if cfg.local_rank == 0:
        print(f"{mode}: dataset {len(ds):_} dataloader {len(dl):_}")

    return dl