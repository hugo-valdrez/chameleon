"""
 Implementation based on:
 - https://youtu.be/IHq1t7NxS8k?si=d9dofGF9n96192R8
 - https://youtu.be/HS3Q_90hnDg?si=6BFVv_jLfQLhuA5i
 - https://d2l.ai/chapter_convolutional-modern/batch-norm.html
 - https://www.youtube.com/watch?v=oLvmLJkmXuc
"""

import torch
import torch.nn as nn
import os


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-8):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.reshape(probs.shape[0], -1)
        targets = targets.reshape(targets.shape[0], -1)

        intersection = (probs * targets).sum(dim=1)
        denominator = probs.sum(dim=1) + targets.sum(dim=1)
        dice_score = (2 * intersection + self.smooth) / (denominator + self.smooth)
        return 1 - dice_score.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        return self.bce(logits, targets) + self.dice(logits, targets)

# Model Configuration
IN_CHANNELS: int = 3
OUT_CHANNELS: int = 1

# Training Hyperparameters
LEARNING_RATE = 1e-4
BATCH_SIZE = 16
NUM_EPOCHS = 10
NUM_WORKERS = 2
PREDICTION_THRESHOLD = 0.5
LOSS_FN = BCEDiceLoss()
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu" -> If I ever want to learn/use CUDA.
DEVICE: str = "cpu"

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
DATA_DIR = os.path.join(BASE_DIR, DATA_FOLDER)
ORIGINAL_FOLDER: str = "original"
SKIN_MASKS_FOLDER: str = "masks"
DATASETS = [
            "Dataset1_HGR"
            ,"Dataset2_TDSD"
            # ,"Dataset3_Schmugge"
            ,"Dataset4_Pratheepan"
            ,"Dataset5_VDM"
            # ,"Dataset6_SFA"
            ,"Dataset7_FSD"
            # "Dataset8_Abdomen" UNSTABLE
            ]
