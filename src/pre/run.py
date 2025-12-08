import os
import glob
import multiprocessing as mp
from tqdm import tqdm

import pandas as pd
import numpy as np
import h5py

from pnpl.datasets import LibriBrainSpeech
from pnpl.datasets.libribrain2025.constants import RUN_KEYS, VALIDATION_RUN_KEYS, TEST_RUN_KEYS

class PNPLDownloader():
    def __init__(
        self,
        out_dir: str = "./data/raw/"
    ):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

    def run(self):
        
        # Remove corrupted file
        train_run_keys = [
            run_key for run_key in RUN_KEYS 
            if run_key not in VALIDATION_RUN_KEYS 
            and run_key not in TEST_RUN_KEYS 
            and run_key != ("0","8","Sherlock4","1")
            ]

        # Download train files
        fpath = os.path.join(self.out_dir, "train")
        if not os.path.exists(fpath):
            print("Collecting train..")
            train_data = LibriBrainSpeech(
                data_path = fpath,
                include_run_keys = train_run_keys,
            )
        else:
            print("Fpath: {} already downloaded.".format(fpath))

        # Download valid files
        fpath = os.path.join(self.out_dir, "valid")
        if not os.path.exists(fpath):
            print("Collecting valid..")
            valid_data = LibriBrainSpeech(
                data_path = fpath,
                include_run_keys = VALIDATION_RUN_KEYS,
            )
        else:
            print("Fpath: {} already downloaded.".format(fpath))

        # Download test files
        fpath = os.path.join(self.out_dir, "test")
        if not os.path.exists(fpath):
            print("Collecting test..")
            test_data = LibriBrainSpeech(
                data_path = fpath,
                include_run_keys = TEST_RUN_KEYS,
            )
        else:
            print("Fpath: {} already downloaded.".format(fpath))

class PNPLProcessor():
    def __init__(
        self, 
        in_dir: str = "./data/raw/", 
        out_dir: str = "./data/processed/", 
    ):
        super().__init__()
        self.in_dir = in_dir
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

        # Create out dirs
        for val in ["train", "valid", "test"]:
            fpath = os.path.join(self.out_dir, val)
            os.makedirs(fpath, exist_ok=True)

    def _normalize(self, data):
        # Robust MAD scaling
        median = np.median(data, axis=1, keepdims=True)
        mad = np.median(np.abs(data - median), axis=1, keepdims=True)
        data = (data - median) / (mad + 1e-12)
        data = np.clip(data, -10, 10)
        return data

    def _load_one(self, fpath):
        with h5py.File(fpath, 'r') as f:
            data = f["data"][:]
            times = f["times"][:]
        return data, times

    def _load_df(self, fpath):
        fpath = fpath.replace("proc-bads+headpos+sss+notch+bp+ds_meg.h5", "events.tsv")
        fpath = fpath.replace("serialised", "events")

        df = pd.read_csv(fpath, sep='\t')
        df = df.loc[df["kind"] == "silence", ["timeds", "duration"]]
        return df

    def _create_labels(self, df, times):
        # Convert to start -> end idxs
        df["start"] = (df["timeds"] // 0.004).astype(int)
        df["end"] = (df["start"] + (df["duration"] // 0.004) + 1).astype(int)

        # Label array
        labels = np.zeros_like(times, dtype=np.float16)
        for start, end in zip(df["start"].values, df["end"].values):
            labels[start:end]= 1.0

        return labels

    def process_helper(self, row):    

        # Load fpaths
        data, times = self._load_one(row["fpath"])
        df = self._load_df(row["fpath"])

        # Sanity check: Check times match
        match = np.arange(times.shape[0])*0.004
        assert np.all(np.abs(times - match) < 1e-3)

        # ===== Preprocess Data =====
        # Norm
        data = self._normalize(data)
        data = data.astype(np.float16)

        # ===== Save Data =====
        # Data
        outpath= row["fpath"].replace(self.in_dir, self.out_dir)
        outpath= outpath.replace(".h5", ".npy")
        os.makedirs(os.path.dirname(outpath), exist_ok=True) # Make directories if needed
        np.save(outpath, data)

        # Label
        if df is not None:
            labels = self._create_labels(df=df, times=times)
            outpath = outpath.replace("meg.npy", "label.npy")
            np.save(outpath, labels)

        return {}

    def run(self,):

        # Load fpaths to process
        fp = os.path.join(self.in_dir, "*/*/derivatives/serialised/*.h5")
        fpaths= sorted(glob.glob(fp))

        # Load metadata
        mp_arr= []
        for f in fpaths:
            mp_arr.append({
                "fpath": f,
                "out_dir": self.out_dir,
                "mode": f.split("/")[3],
            })
        print("mp_arr_len:", len(mp_arr))

        # Cores
        cores= mp.cpu_count()
        print(f"Running on {cores} cores.")
        
        # Run multiprocessing
        with mp.Pool(cores) as pool:
            results= []
            for r in tqdm(pool.imap_unordered(self.process_helper, mp_arr), total=len(mp_arr)):
                results.append(r)

        pool.close()
        pool.join()
        return

if __name__ == "__main__":

    # Collect
    p= PNPLDownloader()
    p.run()

    # Process
    p= PNPLProcessor()
    p.run()