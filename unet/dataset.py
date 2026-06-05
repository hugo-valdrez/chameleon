"""
 Implementation based on:
 - https://youtu.be/IHq1t7NxS8k?si=d9dofGF9n96192R8
 - https://youtu.be/HS3Q_90hnDg?si=6BFVv_jLfQLhuA5i
 - https://d2l.ai/chapter_convolutional-modern/batch-norm.html
 - https://www.youtube.com/watch?v=oLvmLJkmXuc
"""

import os
from PIL import Image
from torch.utils.data import Dataset
import numpy as np

class load(Dataset):
    def __init__(self, data_dir, datasets, original, mask, transform = None, train = True):
        self.data_dir = data_dir
        self.datasets = datasets
        self.transform = transform
        self.suffix = '_train' if train else '_val'
        self.original = original + self.suffix
        self.mask = mask + self.suffix

        self.samples = []
        for dataset in self.datasets:
            dataset_path = os.path.join(self.data_dir, dataset)
            original_path = os.path.join(dataset_path, self.original)
            mask_path = os.path.join(dataset_path, self.mask)

            image_names = sorted(os.listdir(original_path))
            mask_names = sorted(os.listdir(mask_path))

            mask_lookup = {name: name for name in mask_names}
            mask_stem_lookup = {os.path.splitext(name)[0]: name for name in mask_names}
            dataset_samples = []

            for image_name in image_names:
                matched_mask = mask_lookup.get(image_name)
                if matched_mask is None:
                    matched_mask = mask_stem_lookup.get(os.path.splitext(image_name)[0])

                if matched_mask is None:
                    continue

                dataset_samples.append(
                    (os.path.join(original_path, image_name), os.path.join(mask_path, matched_mask))
                )

            matched_masks = {os.path.basename(mask_path) for _, mask_path in dataset_samples}
            skipped_images = len(image_names) - len(dataset_samples)
            skipped_masks = len(mask_names) - len(matched_masks)

            print(
                f"[Dataset: {dataset}] images={len(image_names)} masks={len(mask_names)} "
                f"paired={len(dataset_samples)} skipped_images={skipped_images} skipped_masks={skipped_masks}"
            )

            self.samples.extend(dataset_samples)

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]
        image = np.array(Image.open(image_path).convert("RGB"))
        # L means grayscale
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)
        # We are using a sigmoid as the last activation function, which indicates the probability of being
        #   a white/black pixel.
        # Since all the points are white OR black the values will be 0.0 or 255.0 so what we will do
        #   is change the 255.0 to 1s so it gets normalized.
        mask[mask == 255.0] = 1.0

        if self.transform is not None:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]

        return image, mask
