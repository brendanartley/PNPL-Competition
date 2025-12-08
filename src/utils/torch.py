import pickle

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

#############
## General ##
#############

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def batch_to_device(batch, device):
    if isinstance(batch, dict):
        return {key: batch_to_device(val, device) for key, val in batch.items()}
    elif isinstance(batch, list):
        return [batch_to_device(val, device) for val in batch]
    else:
        return batch.to(device)

def calc_grad_norm(parameters,norm_type=2.):
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.)
    device = parameters[0].grad.device
    total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]), norm_type)
    if torch.logical_or(total_norm.isnan(), total_norm.isinf()):
        total_norm = None
        
    return total_norm

def save_weights(model, cfg, epoch=""):
    if epoch != "":
        epoch = f"_epoch{epoch}"

    if cfg.world_size > 1:
        state_dict= model.module.state_dict()
    else:
        state_dict= model.state_dict()

    # Save weights
    fpath= "./data/checkpoints/{}_{}{}.pt".format(
        cfg.config_file, 
        cfg.seed, 
        epoch,
        )
    torch.save(state_dict, fpath)
    print("SAVED WEIGHTS: ", fpath)
    
    # Save cfg
    fpath= fpath.replace(".pt", ".pkl")
    with open(fpath, "wb") as f:
        pickle.dump(cfg, f)
    print("SAVED CFG: ", fpath)
    
    return

def torch_all_gather(tensor):
    gathered = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor)
    return gathered