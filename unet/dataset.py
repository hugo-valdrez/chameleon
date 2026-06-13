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

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _list_images(path):
    """Filenames in `path` with a recognized image extension. Skips dotfiles
    (e.g. macOS .DS_Store) and any non-image artifacts that get dropped into
    data folders by tooling."""
    return [
        name for name in os.listdir(path)
        if not name.startswith(".")
        and os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS
    ]


class SkinSegmentationDataset(Dataset):
    def __init__(self, data_dir, datasets, transform=None, train=True):
        self.data_dir = data_dir
        self.datasets = datasets
        self.transform = transform
        split = "train" if train else "val"
        original_key = f"original_{split}"
        masks_key = f"masks_{split}"

        # Pair images and masks by filename stem. os.listdir does NOT guarantee
        # order so iterating both folders separately would silently mispair.
        # Iterate the mask side (sparser — visuAAL labels only a subset of
        # FashionPedia); extras on the image side are skipped.
        self.images = []
        self.masks = []
        for dataset in self.datasets:
            original_path = os.path.join(self.data_dir, dataset[original_key])
            mask_path = os.path.join(self.data_dir, dataset[masks_key])

            image_by_stem = {
                os.path.splitext(name)[0]: os.path.join(original_path, name)
                for name in _list_images(original_path)
            }
            mask_names = sorted(_list_images(mask_path))

            for mask_name in mask_names:
                stem = os.path.splitext(mask_name)[0]
                if stem not in image_by_stem:
                    raise FileNotFoundError(
                        f"No matching image for mask '{mask_name}' in dataset "
                        f"'{dataset['name']}' (looked for stem '{stem}' in {original_path})"
                    )
                self.images.append(image_by_stem[stem])
                self.masks.append(os.path.join(mask_path, mask_name))

            # Silent data loss bites hard later — surface drops at construction.
            dropped = len(image_by_stem) - len(mask_names)
            print(
                f"=> {dataset['name']} [{split}]: paired {len(mask_names)} / "
                f"{len(image_by_stem)} images (dropped {dropped} unlabeled)"
            )

        assert len(self.images) == len(self.masks), (
            f"Pair count mismatch: {len(self.images)} images vs {len(self.masks)} masks"
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = np.array(Image.open(self.images[index]).convert("RGB"))
        # Read as uint8 (PIL's native mode='L' dtype) and threshold before the
        # float cast — JPEG compression introduces intermediate values around
        # the 0/255 endpoints, and going uint8 → bool → float32 avoids the
        # uint8 → float32 → bool → float32 round-trip per __getitem__.
        mask = np.asarray(Image.open(self.masks[index]).convert("L"))
        mask = (mask >= 128).astype(np.float32)

        if self.transform is not None:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]

        return image, mask
