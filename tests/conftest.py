"""Shared fixtures for the test suite.

The tests build tiny synthetic on-disk datasets that mirror the visuAAL +
FashionPedia layout (chameleon/data/{train,train_masks,test,val_masks}) so the
real loader code runs against real files — no monkey-patched os.listdir, no
mocked PIL. This keeps the tests honest at the cost of a few KB of tempfile I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pytest
from PIL import Image


# ---------- low-level helpers ----------

def _save_rgb(path: Path, color: tuple[int, int, int] = (180, 120, 100)) -> None:
    Image.fromarray(np.full((16, 16, 3), color, dtype=np.uint8), mode="RGB").save(path)


def _save_mask(path: Path, fill: int = 255) -> None:
    """Save a uniform grayscale mask. fill=0 → all background, 255 → all foreground."""
    Image.fromarray(np.full((16, 16), fill, dtype=np.uint8), mode="L").save(path)


def _save_mixed_mask(path: Path) -> None:
    """Save a mask with both clean and intermediate values to exercise the
    >=128 threshold. Half 255 (fg), quarter 200 (compression noise, still fg),
    quarter 0 (bg)."""
    a = np.zeros((16, 16), dtype=np.uint8)
    a[:8, :] = 255
    a[8:12, :] = 200  # >= 128, should become foreground
    Image.fromarray(a, mode="L").save(path)


# ---------- dataset config fixture ----------

@dataclass
class DatasetLayout:
    """Description of a built tree, returned by the factory fixture."""
    data_dir: Path
    config: list[dict]              # ready to pass to SkinSegmentationDataset
    train_images: list[str]         # filenames written (not paths)
    train_masks: list[str]
    val_images: list[str]
    val_masks: list[str]


@pytest.fixture
def make_dataset_tree(tmp_path: Path) -> Callable[..., DatasetLayout]:
    """Factory: build a tmp_path/data/{train,train_masks,test,val_masks} tree.

    Args:
      train_pairs:  list of stems with both an image and a mask in train split.
      train_orphan_images:  stems with only an image (no mask). Should be
        silently dropped by the loader.
      train_orphan_masks:   stems with only a mask (no image). Should raise.
      val_pairs / val_orphan_*: same for val split.
      image_ext:  '.jpg' (default) or '.png' — exercises the extension allowlist.
      mask_kind:  'binary' (0/255), 'all_bg' (0), 'mixed' (with intermediate).
      junk_files: extra non-image files to drop into folders (e.g. '.DS_Store').
      dataset_name: visible in error messages and log lines.

    Returns the layout description; the tree itself lives under tmp_path/data/.
    """

    def _factory(
        *,
        train_pairs: Iterable[str] = ("a", "b", "c"),
        train_orphan_images: Iterable[str] = (),
        train_orphan_masks: Iterable[str] = (),
        val_pairs: Iterable[str] = ("v1",),
        val_orphan_images: Iterable[str] = (),
        val_orphan_masks: Iterable[str] = (),
        image_ext: str = ".jpg",
        mask_kind: str = "binary",
        junk_files: Iterable[str] = (),
        dataset_name: str = "synth",
    ) -> DatasetLayout:
        data_dir = tmp_path / "data"
        dirs = {
            "train": data_dir / "train",
            "train_masks": data_dir / "train_masks",
            "test": data_dir / "test",
            "val_masks": data_dir / "val_masks",
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        def _write_image(folder: Path, stem: str) -> str:
            name = f"{stem}{image_ext}"
            _save_rgb(folder / name)
            return name

        def _write_mask(folder: Path, stem: str) -> str:
            # Masks share the image extension by visuAAL convention (JPEG).
            name = f"{stem}{image_ext}"
            if mask_kind == "mixed":
                _save_mixed_mask(folder / name)
            elif mask_kind == "all_bg":
                _save_mask(folder / name, fill=0)
            else:
                _save_mask(folder / name, fill=255)
            return name

        train_images, train_masks = [], []
        for s in train_pairs:
            train_images.append(_write_image(dirs["train"], s))
            train_masks.append(_write_mask(dirs["train_masks"], s))
        for s in train_orphan_images:
            train_images.append(_write_image(dirs["train"], s))
        for s in train_orphan_masks:
            train_masks.append(_write_mask(dirs["train_masks"], s))

        val_images, val_masks = [], []
        for s in val_pairs:
            val_images.append(_write_image(dirs["test"], s))
            val_masks.append(_write_mask(dirs["val_masks"], s))
        for s in val_orphan_images:
            val_images.append(_write_image(dirs["test"], s))
        for s in val_orphan_masks:
            val_masks.append(_write_mask(dirs["val_masks"], s))

        # Junk files are dropped into every folder; the extension filter must
        # ignore them rather than blowing up.
        for junk in junk_files:
            for d in dirs.values():
                (d / junk).write_bytes(b"\x00\x01\x02")

        config = [{
            "name": dataset_name,
            "original_train": "train",
            "masks_train": "train_masks",
            "original_val": "test",
            "masks_val": "val_masks",
        }]
        return DatasetLayout(
            data_dir=data_dir,
            config=config,
            train_images=train_images,
            train_masks=train_masks,
            val_images=val_images,
            val_masks=val_masks,
        )

    return _factory


@pytest.fixture
def simple_tree(make_dataset_tree) -> DatasetLayout:
    """Convenience: a small balanced tree with 3 train pairs and 1 val pair."""
    return make_dataset_tree()
