import os
import glob
import random
from tqdm import tqdm

import numpy as np
from scipy.signal.windows import gaussian
import torch

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, mode="train"):
        self.cfg = cfg
        self.mode = mode

        self.data, self.labels= self.load_metadata()

    def load_metadata(self, ):
        
        # Fpaths
        f = "./data/processed/{}*/*/derivatives/serialised/*_meg.npy".format(self.mode)
        fpaths = sorted(glob.glob(f))
        if self.mode in ["val", "test"]:
            f = "./data/processed/{}*/*/derivatives/serialised/*_meg.npy".format(
                "val" if self.mode == "test" else "test",
                )
            fpaths += sorted(glob.glob(f))

        # Load
        data = []
        labels = []
        for f in tqdm(fpaths):
            lpath = f.replace("meg.npy", "label.npy")

            if self.mode == "train":
                mmap_mode="r"
            else:
                mmap_mode= None

            # Data
            arr= np.load(f, mmap_mode=mmap_mode)
            data.append(arr)

            # Label
            if os.path.exists(lpath):
                lbl= np.load(lpath)
                
                # Smooth label
                if self.mode == "train":
                    lbl= self.smooth_label(lbl, std=self.cfg.window_std)

                labels.append(lbl)
            else:
                labels.append(np.zeros((1,)))

        return data, labels

    def smooth_label(self, arr, std, window_size=500):
        if std == 0:
            return arr
        kernel = gaussian(window_size, std=std)
        kernel /= kernel.sum()
        smoothed = np.convolve(arr, kernel, mode='same')
        return np.maximum(arr, smoothed)

    def add_noise(self, arr, noise_factor=0.01):
        noise = np.random.uniform(-noise_factor, noise_factor, arr.shape)
        return arr + noise

    def __getitem__(self, idx):
        
        if self.mode == "train":
 
            # Select data
            idx= np.random.randint(0, len(self.data))
            x = self.data[idx]
            y = self.labels[idx]

            # Normal crop
            start = np.random.randint(0, x.shape[-1] - self.cfg.seq_len)
            x = x[:, start:start+self.cfg.seq_len].copy()
            y = y[start:start+self.cfg.seq_len].copy()

            # Noise
            if self.cfg.noise_factor > 0.0 and random.random() < 1.0:
                x= self.add_noise(x, noise_factor=self.cfg.noise_factor)

        
        else:
            x = self.data[idx]
            y = self.labels[idx]
        # print(x.shape, y.shape)

        return {
            'input': x, 
            'target': y,
            }
    
    def __len__(self,):
        if self.mode == "train":
            return self.cfg.train_steps * self.cfg.batch_size
        else:
            return len(self.data)


if __name__ == "__main__":
    from src.configs.wavenet1d import cfg

    for mode in ["train"]:
    # for mode in ["train", "val", "test", "holdout"]:
        ds = CustomDataset(cfg, mode=mode)
        for i in range(min(5, len(ds))):
            z = ds[i]