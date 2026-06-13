"""
 Implementation based on:
 - https://youtu.be/IHq1t7NxS8k?si=d9dofGF9n96192R8
 - https://youtu.be/HS3Q_90hnDg?si=6BFVv_jLfQLhuA5i
 - https://d2l.ai/chapter_convolutional-modern/batch-norm.html
 - https://www.youtube.com/watch?v=oLvmLJkmXuc
"""

import os
import random
import re
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import torch.optim as optim
from model import UNet
from configs import *
from utils import (
    load_model,
    save_checkpoint,
    get_loaders,
    get_metrics
)

KEEP_LAST_N_CHECKPOINTS = 3


def seed_everything(seed: int) -> None:
    """Seed every RNG that can affect training so runs are reproducible. Note:
    full determinism on CUDA also needs torch.backends.cudnn.deterministic and
    benchmark=False, which can cost perf — skipping that here."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_fn(loader, model, optimizer, loss_fn):
    loop = tqdm(loader)
    total_loss = 0

    for _, (data, targets) in enumerate(loop):
        data = data.to(device=DEVICE)
        targets = targets.float().unsqueeze(1).to(device=DEVICE)

        # forward pass
        predictions = model(data)
        loss = loss_fn(predictions, targets)
        # .item() detaches the value from the autograd graph. Adding the raw tensor
        # would keep every batch's computation graph alive for the whole epoch.
        total_loss += loss.item()

        # backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # update tqdm loop
        loop.set_postfix(loss=loss.item())

    return total_loss/len(loader)

def main():
    seed_everything(SEED)
    print(f"=> Device: {DEVICE} (pin_memory={PIN_MEMORY})")

    # ImageNet RGB statistics. Standard normalization for natural images;
    # zero-mean inputs work better than just /255 even with BatchNorm downstream.
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    train_transformations = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            # Horizontal flip is realistic for body images (people face either way).
            A.HorizontalFlip(p=0.5),
            # Small rotations are more realistic than vertical flips for human skin.
            A.Rotate(limit=15, p=0.5, border_mode=0),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
            ToTensorV2(),
        ],
    )

    val_transformations = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
            ToTensorV2(),
        ],
    )

    model = UNet(in_channels=IN_CHANNELS, out_channels=OUT_CHANNELS).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # ReduceLROnPlateau halves the LR when validation Dice stops improving.
    # mode='max' because we want Dice to go UP. Patience=2 → wait 2 stagnant
    # epochs before reducing. Helps the model settle into a minimum.
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )

    print('=> Loading data...')
    train_loader, val_loader = get_loaders(
        DATA_DIR,
        DATASETS,
        BATCH_SIZE,
        train_transformations,
        val_transformations,
        NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    print('=> Data loaded with success ✓')

    os.makedirs(MODEL_PATH, exist_ok=True)
    metrics = []
    model_number = 0
    # Anchored to MODEL_NAME so a future rename (or a stray file in model/)
    # doesn't silently misparse via the old positional split.
    epoch_re = re.compile(rf'^{re.escape(MODEL_NAME)}_E(\d+)\.pth\.tar$')
    epoch_by_name = {n: int(m.group(1)) for n in os.listdir(MODEL_PATH) if (m := epoch_re.match(n))}
    if LOAD_MODEL and epoch_by_name:
        model_number = max(epoch_by_name.values())
        model_name = f'{MODEL_NAME}_E{model_number}.pth.tar'
        # map_location ensures a checkpoint saved on one machine (e.g. MPS on
        # Mac) loads cleanly on another (e.g. CUDA on Windows or CPU fallback).
        checkpoint = torch.load(os.path.join(MODEL_PATH, model_name), map_location=DEVICE)
        load_model(checkpoint, model)
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if "metrics" in checkpoint:
            metrics = checkpoint["metrics"]
            print(f"Loaded {len(metrics)} previous metrics records with success ✓")
    elif LOAD_MODEL:
        print(f"=> No checkpoints in {MODEL_PATH}, training from scratch")
    
    for epoch in range(model_number + 1, NUM_EPOCHS + model_number + 1):
        print(f"=> Epoch {epoch}/{NUM_EPOCHS + model_number}")
        average_loss = train_fn(train_loader, model, optimizer, LOSS_FN)
        print(f"Average loss: {average_loss:.4f}")
        
        epoch_metrics = get_metrics(val_loader, model, device=DEVICE)
        epoch_metrics['average_loss'] = average_loss
        metrics.append(epoch_metrics)

        # Step the scheduler on the val Dice. If it plateaus, the LR drops.
        scheduler.step(epoch_metrics['mean_dice_coeff'])

        checkpoint = {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "metrics": metrics
        }
        save_checkpoint(checkpoint, f"{MODEL_PATH}/{MODEL_NAME}_E{epoch}.pth.tar")

        # Cap disk usage. Each checkpoint is ~3x the model size (params + Adam
        # moments + scheduler + metrics), so leaving every epoch in place
        # accumulates GB across resumes.
        existing = {n: int(m.group(1)) for n in os.listdir(MODEL_PATH) if (m := epoch_re.match(n))}
        for name, ep in existing.items():
            if ep <= epoch - KEEP_LAST_N_CHECKPOINTS:
                os.remove(os.path.join(MODEL_PATH, name))

    # Need to develop the metrics plotting here.

if __name__ == "__main__":
    main()