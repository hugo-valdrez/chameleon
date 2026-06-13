"""
 Implementation based on:
 - https://youtu.be/IHq1t7NxS8k?si=d9dofGF9n96192R8
 - https://youtu.be/HS3Q_90hnDg?si=6BFVv_jLfQLhuA5i
 - https://d2l.ai/chapter_convolutional-modern/batch-norm.html
 - https://www.youtube.com/watch?v=oLvmLJkmXuc
"""

import os
import torch
import torch.nn as nn
from losses import BCEDiceLoss

# Reproducibility — seed every RNG at process start. Override per-experiment
# rather than per-run if you want different inits.
SEED: int = 42

# Model Configuration
IN_CHANNELS: int = 3
OUT_CHANNELS: int = 1

# Training Hyperparameters
LEARNING_RATE = 1e-4
BATCH_SIZE = 16
NUM_EPOCHS = 10
NUM_WORKERS = 2
# BCEWithLogitsLoss - "This loss combines a Sigmoid layer and the BCELoss in one single class.
#   This version is more numerically stable than using a plain Sigmoid followed by a BCELoss as, by combining the operations into one layer,
#   we take advantage of the log-sum-exp trick for numerical stability." @https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html
# BCEDiceLoss = BCE + Dice — BCE handles per-pixel classification, Dice directly
#   optimizes the overlap metric and helps under class imbalance (skin pixels are
#   typically <50% of the image).
LOSS_FN = BCEDiceLoss()
# Prefer CUDA (Windows PC w/ NVIDIA), then MPS (Apple Silicon Mac), else CPU.
# Override at the shell with DEVICE=cpu/cuda/mps to force a specific backend
# (useful for debugging or comparing perf across the same machine).
DEVICE: str = os.environ.get(
    "DEVICE",
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu",
)
# pin_memory only helps with CUDA host→device transfers. MPS doesn't implement
# pinned memory and PyTorch will warn + ignore the flag; CPU has nothing to pin
# for. So narrow this to CUDA only.
PIN_MEMORY: bool = DEVICE == "cuda"

# Model Loading/Saving
LOAD_MODEL = True
BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER: str = "model"
MODEL_PATH = os.path.join(BASE_DIR, MODEL_FOLDER)
MODEL_NAME = "model_checkpoint"

# Image Configuration
# It has to be divisible by 16 because we are doing 4 down pool convolutions, which means 2^4 = 16.
IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256
DATA_FOLDER: str = "data"
# Data lives at the repo root (chameleon/data), not inside unet/.
DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, os.pardir, DATA_FOLDER))

# Each entry is a dataset whose folders sit directly under DATA_DIR. Masks
# drive the pairing: a mask without a matching image stem is an error; extras
# on the image side are silently skipped (visuAAL only labels a subset of
# FashionPedia).
DATASETS = [
    {
        "name": "visuAAL",
        "original_train": "train",
        "masks_train": "train_masks",
        "original_val": "test",
        "masks_val": "val_masks",
    },
]