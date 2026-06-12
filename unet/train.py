"""
 Implementation based on:
 - https://youtu.be/IHq1t7NxS8k?si=d9dofGF9n96192R8
 - https://youtu.be/HS3Q_90hnDg?si=6BFVv_jLfQLhuA5i
 - https://d2l.ai/chapter_convolutional-modern/batch-norm.html
 - https://www.youtube.com/watch?v=oLvmLJkmXuc
"""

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
        ORIGINAL_FOLDER,
        SKIN_MASKS_FOLDER,
        BATCH_SIZE,
        train_transformations,
        val_transformations,
        NUM_WORKERS
    )
    print('=> Data loaded with success ✓')

    metrics = []
    model_number = 0
    if LOAD_MODEL:
        saved_models = os.listdir(MODEL_FOLDER)
        saved_models.sort()
        model_number += max(int(name.split('_')[2].split('.')[0].replace('E', '')) for name in saved_models)
        model_name = f'{MODEL_NAME}_E{model_number}.pth.tar'
        model_path = os.path.join(MODEL_FOLDER, model_name)
        checkpoint = torch.load(model_path)
        load_model(checkpoint, model)
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if "metrics" in checkpoint:
            metrics = checkpoint["metrics"]
            print(f"Loaded {len(metrics)} previous metrics records with success ✓")
    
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
    
    # Need to develop the metrics plotting here.

if __name__ == "__main__":
    main()