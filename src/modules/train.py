import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler

import numpy as np
from tqdm import tqdm
import gc
import math

from src.utils import (
    flatten_dict,
    calc_grad_norm,
    batch_to_device,
    save_weights,
    count_parameters,
    torch_all_gather,
)

from src.modules.utils import (
    get_optimizer,
    get_scheduler,
    get_logger,
    get_model,
)

from src.data.utils import get_dataset, get_dataloader
from src.models.ema import ModelEMA

from monai.inferers import sliding_window_inference
from torchmetrics import F1Score, AUROC, Precision, Recall

def run_eval(model, val_ds, val_dl, val_metrics, cfg):
    if cfg.world_size > 1:
        dist.barrier()
    model.eval()

    progress_bar = tqdm(range(len(val_dl)), disable=cfg.local_rank != 0)
    val_itr = iter(val_dl)
    logits= []
    targets= []
    labels= []

    with torch.no_grad():
        for itr in progress_bar:
            with autocast(cfg.device.type):

                batch= next(val_itr)
                if cfg.world_size > 1:
                    batch = batch_to_device(batch, cfg.local_rank) 
                else:
                    batch = batch_to_device(batch, cfg.device) 

                # Sliding window
                # NOTE: Only 1 sample in valid + test
                batch["input"]= batch["input"].float()

                preds = sliding_window_inference(
                    inputs= batch["input"],
                    roi_size= cfg.seq_len,
                    predictor= model,
                    overlap= 0.95,
                    sw_batch_size= cfg.batch_size,
                    progress=True,

                )

                # Append
                logits.append(preds.squeeze())
                labels.append(batch["target"].float().squeeze())

        logits = torch.concatenate(logits)
        labels = torch.concatenate(labels)

        # Loss
        if cfg.world_size > 1:
            loss_fn = model.module.loss_fn
        else:
            loss_fn= model.loss_fn

        loss = loss_fn(
            input=logits,
            target=labels,
        ).item()

        val_metrics["val"]["loss"]= loss

        # Scale to proba threshold
        logits_prob = torch.sigmoid(logits)
        logits_class = (logits_prob > 0.5).long()
        labels_int = labels.long()

        # Initialize metrics
        f1_macro = F1Score(task='binary').to(logits.device)
        auroc = AUROC(task='binary').to(logits.device)
        precision = Precision(task='binary').to(logits.device)
        recall = Recall(task='binary').to(logits.device)

        # Calculate metrics
        val_metrics["val"]["f1_macro"] = f1_macro(logits_class, labels_int).item()
        val_metrics["val"]["auroc"] = auroc(logits_prob, labels_int).item()
        val_metrics["val"]["prec_sil"] = precision(logits_class, labels_int).item()
        val_metrics["val"]["rec_sil"] = recall(logits_class, labels_int).item()

        # Inverted for class 0 (assuming silence=1, speech=0)
        val_metrics["val"]["prec_spe"] = precision(1 - logits_class, 1 - labels_int).item()
        val_metrics["val"]["rec_spe"] = recall(1 - logits_class, 1 - labels_int).item()

        def find_best_threshold(logits_prob, labels, thresholds=np.arange(0.1, 0.9, 0.05)):
            best_f1 = 0
            best_thresh = 0.5
            
            for thresh in thresholds:
                logits_class = (logits_prob > thresh).long()
                f1 = f1_macro(logits_class, labels_int).item()
                if f1 > best_f1:
                    best_f1 = f1
                    best_thresh = thresh
            
            return best_thresh
        
        # Find optimal threshold for F1 score
        best_thresh= find_best_threshold(logits_prob, labels_int)
        val_metrics["val"]["f1_macro_best"] = f1_macro((logits_prob > best_thresh).long(), labels_int).item()
        val_metrics["val"]["f1_macro_thresh"] = best_thresh

    if cfg.world_size > 1:
        dist.barrier()

    return val_metrics

def train(cfg):

    # Load logger
    if cfg.local_rank != 0:
        cfg.logger= None
    logger= get_logger(cfg)

    # Datasets / dataloaders
    train_ds= get_dataset(cfg, mode="train")
    if cfg.world_size > 1:
        sampler= DistributedSampler(
            train_ds, 
            num_replicas=cfg.world_size, 
            rank=cfg.local_rank,
            )
    else:
        sampler= None
    train_dl= get_dataloader(train_ds, cfg, mode="train", sampler=sampler)

    val_ds= get_dataset(cfg, mode="val")
    if cfg.world_size > 1:
        sampler= DistributedSampler(
            val_ds, 
            num_replicas=cfg.world_size, 
            rank=cfg.local_rank,
            )
    else:
        sampler= None
    val_dl= get_dataloader(val_ds, cfg, mode="val", sampler=sampler)

    # Model / optimizer / scheduler
    model = get_model(cfg)
    model= model.to(cfg.local_rank)

    if cfg.local_rank == 0:
        n_params = count_parameters(model)
        logger.log({"n_params": n_params}, commit=True)
        print("n_params: {:_}".format(n_params))

    if cfg.compile:
        cap = torch.cuda.get_device_properties(cfg.local_rank).major
        if cap >= 7:
            if cfg.local_rank == 0:
                print("Using torch.compile()..")
            model = torch.compile(model, **dict(fullgraph=False, dynamic=False, mode="default"))
            model = model.to(cfg.local_rank)

    if cfg.world_size > 1:
        model= DistributedDataParallel(
            model, 
            device_ids=[cfg.local_rank], 
            )
    else:
        model.to(cfg.device)

    optimizer = get_optimizer(model, cfg)
    scheduler = get_scheduler(optimizer, cfg, n_steps=len(train_dl)*cfg.epochs)

    if cfg.mixed_precision:
        scaler = GradScaler(cfg.device.type)
    else:
        scaler = None

    # Training Loop
    train_metrics= {"train": {}, "lr": None, "epoch": None}
    val_metrics= {"val": {}}
    ema_model= None
    total_grad_norm = None    
    total_grad_norm_after_clip = None
    optimizer.zero_grad()
    i= 0
    epoch= 0
    val_best = 0.0

    if cfg.train:
        for epoch in range(cfg.epochs):
            grad_norms= []
            grad_norms_clipped= []
            gc.collect()

            if cfg.local_rank == 0: 
                train_metrics["epoch"] = epoch

            if cfg.local_rank == 0 and cfg.ema == True and epoch == 0:
                print("Starting EMA..")
                ema_model= ModelEMA(model, decay=cfg.ema_decay)

            if cfg.world_size > 1:
                train_dl.sampler.set_epoch(epoch)
                dist.barrier()

            progress_bar = tqdm(range(len(train_dl)), disable=cfg.local_rank != 0)
            tr_itr = iter(train_dl)
            
            # Batches
            model.train()
            for itr in progress_bar:
                i += 1
                
                try:
                    batch= next(tr_itr)
                except Exception as e:
                    print(f"Batch failed: {e}")
                    continue

                if cfg.world_size > 1:
                    batch= batch_to_device(batch, device=cfg.local_rank)
                else:
                    batch= batch_to_device(batch, device=cfg.device)

                # Forward Pass
                if cfg.mixed_precision:
                    with autocast(cfg.device.type):
                        output= model(batch)
                else:
                    output= model(batch)
                loss= output["loss"]

                # Backward pass
                if cfg.mixed_precision:
                    scaler.scale(loss).backward()
                    if i % cfg.grad_accumulation == 0:
                        if (cfg.track_grad_norm) or (cfg.grad_clip > 0):
                            scaler.unscale_(optimizer)
                        if cfg.track_grad_norm:
                            total_grad_norm = calc_grad_norm(model.parameters(), cfg.grad_norm_type)
                            if total_grad_norm is not None:
                                grad_norms.append(total_grad_norm.item())
                        if cfg.grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                        if cfg.track_grad_norm:
                            total_grad_norm_after_clip = calc_grad_norm(model.parameters(), cfg.grad_norm_type)
                            if total_grad_norm_after_clip is not None:
                                grad_norms_clipped.append(total_grad_norm_after_clip.item())
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad()
                else:
                    loss.backward()
                    if i % cfg.grad_accumulation == 0:
                        if cfg.track_grad_norm:
                            total_grad_norm = calc_grad_norm(model.parameters())
                            if total_grad_norm is not None:
                                grad_norms.append(total_grad_norm.item())
                        if cfg.grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                        if cfg.track_grad_norm:
                            total_grad_norm_after_clip = calc_grad_norm(model.parameters(), cfg.grad_norm_type)
                            if total_grad_norm_after_clip is not None:
                                grad_norms_clipped.append(total_grad_norm_after_clip.item())
                        optimizer.step()
                        optimizer.zero_grad() 

                if i%10 == 0 and ema_model is not None:
                    ema_model.update(model)

                if scheduler is not None and cfg.scheduler != "ReduceLROnPlateau":
                    scheduler.step()
                    
                # Train Logging
                if cfg.local_rank == 0 and i % cfg.logging_steps == 0:
                    train_metrics["train"]["loss"]= loss.item()
                    train_metrics["lr"]= cfg.lr if scheduler is None else scheduler.get_last_lr()[0]

                    if cfg.track_grad_norm:
                        train_metrics["grad_norm"] = np.mean(grad_norms[-10:])
                        train_metrics["grad_norm_clipped"] = np.mean(grad_norms_clipped[-10:])
            
                    # Log
                    progress_bar.set_postfix(flatten_dict(train_metrics | val_metrics))
                    logger.log(train_metrics, commit=True)
                    pass

            # Run eval
            if ema_model is not None:
                val_metrics= run_eval(ema_model.module, val_ds, val_dl, val_metrics, cfg)
            else:
                val_metrics= run_eval(model, val_ds, val_dl, val_metrics, cfg)
            model.train()

            # Log improvenment
            if val_metrics["val"]["auroc"] > val_best:
                print("1 point for Gryffindor!")
                print("  val: {:.3f} -> {:.3f}".format(val_best, val_metrics["val"]["auroc"]))
                val_best = val_metrics["val"]["auroc"]

                # Save weights
                if i > 1 and cfg.local_rank == 0 and cfg.save_weights:
                    if ema_model is not None:
                        save_weights(ema_model.module, cfg, epoch="best")
                    else:
                        save_weights(model, cfg, epoch="best")

            # Early stopping
            if early_stop is not None:
                if early_stop(val_metrics["val"]["auroc"]):
                    break

            if cfg.local_rank == 0 and cfg.scheduler == "ReduceLROnPlateau":
                scheduler.step(val_metrics["val"]["loss"])

            if cfg.local_rank == 0:
                logger.log(val_metrics, commit=True)

            if "loss" in train_metrics["train"] and math.isnan(train_metrics["train"]["loss"]):
                print("NAN_LOSS detected. Terminating training..")
                break


    # Final eval
    if ema_model is not None:
        val_metrics= run_eval(ema_model.module, val_ds, val_dl, val_metrics, cfg)
    else:
        val_metrics= run_eval(model, val_ds, val_dl, val_metrics, cfg)

    if cfg.local_rank == 0:
        logger.log(val_metrics)
        print(val_metrics)

    # Save weights
    if cfg.local_rank == 0 and cfg.save_weights:
        if ema_model is not None:
            save_weights(ema_model.module, cfg, epoch="last")
        else:
            save_weights(model, cfg, epoch="last")

    logger.finish()
    return
