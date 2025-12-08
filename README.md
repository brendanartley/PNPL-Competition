## 2nd Place Solution

<h1 align="center">
<img src="./imgs/libribrain-logo.png" alt="Logo" width="800">
</h1>

This repository contains training code for the 2nd place solution of the 2025 PNPL Speech Detection competition [here](https://neural-processing-lab.github.io/2025-libribrain-competition/leaderboard/speech_detection_standard/).

TLDR; My solution uses an ensemble of TimeSeriesTransformers and WaveNets, robust input scaling, and Quantile Thresholding during inference.

## Preprocessing

Firstly, each sequence is scaled using the Median Absolute Deviation. Then, during training, we randomly sample sequences of 2048 values from each session. We use 1 holdout session for validating experiments. During training, we apply Mixup and UniformNoise to the signal to reduce the likelihood of overfitting to the training set.

The labels were smoothed so that boundaries between silence and speech were not heavily penalized.

## Architecture

Model 1: Wavenet

The most performant model was a stacked Wavenet architecture. The model input is all 306 channels and uses dilated 1D convolutions to extract features. We differ from the original architecture by using 3 activation functions, adding more 1D convolutions per block, and modifying the skip connections. It was important to use specific initialization functions for each convolutional block; otherwise, the network would not learn. These architectural changes increased the predictive capacity and were tuned specifically for the LibriBrain dataset.


Model 2: Hybrid CNN-Transformer

Next, we trained a hybrid CNN-transformer model with RoPE (Rotary Position Embeddings). We found that replacing the transformer linear layers with small WaveBlocks increased performance. Although this architecture was not as strong as the pure WaveNet architecture, ensembling the two together yielded better overall scores.

## Inference

During inference, we used Quantile thresholding to fix the number of predictions as Speech or Silence. This is risky, as a shift in label distribution can yield worse scores. Quantile thresholding was used purely to optimize the metric, and for real-world deployment, we would recommend classifying based on a fixed threshold.


## Setup

1. Setup environment

The models were trained on a 1x4090, though any Nvidia GPU with >= 6GB of vRAM should work.

```
conda create --prefix ../pnpl_env python=3.10
conda activate ../pnpl_env
conda install nvidia::cuda
conda install pytorch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 monai==1.4.0 wandb==0.19.6 tqdm==4.67.1
pip install -r requirements.txt
```

2. Download and process data

By default this will download and process all the data under the `./data/` folder.

```
python -m src.pre.run
```

3. Train models

Model weights will be saved to `./data/checkpoints/`. By default, the script assumes 1 GPU is available.

```
# Make exectuable
chmod u+x ./run.sh

# Run training in background
nohup ./run.sh > nohup.out &
```
