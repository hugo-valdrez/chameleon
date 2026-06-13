"""Tests for unet/dataset.py — SkinSegmentationDataset and _list_images."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from dataset import SkinSegmentationDataset, _list_images, IMAGE_EXTENSIONS


# ---------- _list_images helper ----------

class TestListImages:
    def test_keeps_recognized_image_extensions(self, tmp_path):
        for name in ["a.jpg", "b.JPG", "c.png", "d.jpeg", "e.bmp"]:
            (tmp_path / name).touch()
        assert sorted(_list_images(tmp_path)) == ["a.jpg", "b.JPG", "c.png", "d.jpeg", "e.bmp"]

    def test_skips_dotfiles(self, tmp_path):
        """macOS Finder writes .DS_Store into any visited folder; the loader must skip it."""
        (tmp_path / "real.jpg").touch()
        (tmp_path / ".DS_Store").write_bytes(b"\x00")
        (tmp_path / ".hidden.jpg").touch()  # dotfile takes precedence over extension
        assert _list_images(tmp_path) == ["real.jpg"]

    def test_skips_non_image_extensions(self, tmp_path):
        (tmp_path / "ok.jpg").touch()
        (tmp_path / "readme.txt").touch()
        (tmp_path / "log").touch()  # no extension
        (tmp_path / "archive.zip").touch()
        assert _list_images(tmp_path) == ["ok.jpg"]

    def test_extension_match_is_case_insensitive(self, tmp_path):
        for name in ["a.JPG", "b.PnG", "c.Tiff"]:
            (tmp_path / name).touch()
        assert sorted(_list_images(tmp_path)) == ["a.JPG", "b.PnG", "c.Tiff"]

    def test_image_extensions_set_is_lowercase(self):
        """The lookup in _list_images lowercases the extension, so the
        allowlist must hold lowercase entries to match. Regression guard."""
        assert all(ext == ext.lower() for ext in IMAGE_EXTENSIONS)


# ---------- SkinSegmentationDataset.__init__: pairing semantics ----------

class TestPairing:
    def test_pairs_by_filename_stem(self, simple_tree):
        ds = SkinSegmentationDataset(
            data_dir=str(simple_tree.data_dir),
            datasets=simple_tree.config,
            transform=None,
            train=True,
        )
        assert len(ds) == len(simple_tree.train_masks) == 3
        # Each image path's stem must equal its paired mask path's stem.
        for img_path, mask_path in zip(ds.images, ds.masks):
            img_stem = img_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            mask_stem = mask_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            assert img_stem == mask_stem

    def test_train_and_val_splits_use_different_folders(self, simple_tree):
        train_ds = SkinSegmentationDataset(
            data_dir=str(simple_tree.data_dir), datasets=simple_tree.config, train=True
        )
        val_ds = SkinSegmentationDataset(
            data_dir=str(simple_tree.data_dir), datasets=simple_tree.config, train=False
        )
        assert len(train_ds) == 3
        assert len(val_ds) == 1
        # No path overlap between splits.
        assert set(train_ds.images).isdisjoint(set(val_ds.images))
        assert set(train_ds.masks).isdisjoint(set(val_ds.masks))

    def test_silently_drops_unmatched_images(self, make_dataset_tree):
        """visuAAL labels only a subset of FashionPedia; images with no mask
        should be skipped, not raise."""
        tree = make_dataset_tree(
            train_pairs=["a", "b"],
            train_orphan_images=["c", "d", "e"],  # 3 extra images with no mask
        )
        ds = SkinSegmentationDataset(
            data_dir=str(tree.data_dir), datasets=tree.config, train=True
        )
        assert len(ds) == 2

    def test_raises_on_mask_without_matching_image(self, make_dataset_tree):
        """If a mask has no matching image, that's an error (label points at nothing)."""
        tree = make_dataset_tree(
            train_pairs=["a"],
            train_orphan_masks=["orphan_mask"],
        )
        with pytest.raises(FileNotFoundError) as exc_info:
            SkinSegmentationDataset(
                data_dir=str(tree.data_dir), datasets=tree.config, train=True
            )
        msg = str(exc_info.value)
        assert "orphan_mask" in msg
        assert "synth" in msg  # dataset name surfaced for debuggability

    def test_dataset_iteration_is_deterministic(self, simple_tree):
        """Two construction passes must produce the same (image, mask) pair order
        regardless of os.listdir's underlying nondeterminism."""
        a = SkinSegmentationDataset(
            data_dir=str(simple_tree.data_dir), datasets=simple_tree.config, train=True
        )
        b = SkinSegmentationDataset(
            data_dir=str(simple_tree.data_dir), datasets=simple_tree.config, train=True
        )
        assert a.images == b.images
        assert a.masks == b.masks

    def test_ds_store_in_image_folder_is_ignored(self, make_dataset_tree):
        """Regression: a stray .DS_Store mustn't sneak into image_by_stem or
        match a same-named mask."""
        tree = make_dataset_tree(
            train_pairs=["a", "b"],
            junk_files=[".DS_Store"],
        )
        # Must not raise and must pair the real files only.
        ds = SkinSegmentationDataset(
            data_dir=str(tree.data_dir), datasets=tree.config, train=True
        )
        assert len(ds) == 2

    def test_multiple_datasets_concatenate(self, tmp_path):
        """Two dataset entries in the config should both be loaded."""
        from PIL import Image as _PILImage
        d = tmp_path / "data"
        for sub in ["A/imgs_t", "A/msk_t", "A/imgs_v", "A/msk_v",
                    "B/imgs_t", "B/msk_t", "B/imgs_v", "B/msk_v"]:
            (d / sub).mkdir(parents=True)
        for prefix, folder in [("a1", "A/imgs_t"), ("a2", "A/imgs_t"),
                               ("b1", "B/imgs_t")]:
            _PILImage.fromarray(np.zeros((8, 8, 3), dtype=np.uint8), "RGB").save(d / folder / f"{prefix}.jpg")
        for prefix, folder in [("a1", "A/msk_t"), ("a2", "A/msk_t"),
                               ("b1", "B/msk_t")]:
            _PILImage.fromarray(np.full((8, 8), 255, dtype=np.uint8), "L").save(d / folder / f"{prefix}.jpg")
        # Need val folders to be non-empty for the (irrelevant) val side to be
        # constructible — but we only test train=True here, so leave val empty.

        config = [
            {"name": "A", "original_train": "A/imgs_t", "masks_train": "A/msk_t",
             "original_val": "A/imgs_v", "masks_val": "A/msk_v"},
            {"name": "B", "original_train": "B/imgs_t", "masks_train": "B/msk_t",
             "original_val": "B/imgs_v", "masks_val": "B/msk_v"},
        ]
        ds = SkinSegmentationDataset(data_dir=str(d), datasets=config, train=True)
        assert len(ds) == 3  # 2 from A + 1 from B


# ---------- __getitem__: image/mask loading and mask binarization ----------

class TestGetItem:
    def test_returns_rgb_image_and_float_mask(self, simple_tree):
        ds = SkinSegmentationDataset(
            data_dir=str(simple_tree.data_dir), datasets=simple_tree.config, train=True
        )
        image, mask = ds[0]
        assert image.ndim == 3 and image.shape[-1] == 3
        assert image.dtype == np.uint8
        assert mask.ndim == 2
        assert mask.dtype == np.float32

    def test_mask_is_strictly_binary(self, simple_tree):
        ds = SkinSegmentationDataset(
            data_dir=str(simple_tree.data_dir), datasets=simple_tree.config, train=True
        )
        _, mask = ds[0]
        assert set(np.unique(mask).tolist()).issubset({0.0, 1.0})

    def test_intermediate_mask_values_threshold_to_one(self, make_dataset_tree):
        """JPEG compression / antialiased mask edges produce values like 200.
        These must threshold to 1.0 (foreground), not 0.0."""
        tree = make_dataset_tree(train_pairs=["a"], mask_kind="mixed")
        ds = SkinSegmentationDataset(
            data_dir=str(tree.data_dir), datasets=tree.config, train=True
        )
        _, mask = ds[0]
        # mixed_mask fills rows 0..12 with values >=200 (fg) and 12..16 with 0 (bg).
        # So 12 rows × 16 cols = 192 fg pixels, 4 × 16 = 64 bg pixels.
        assert int(mask.sum()) == 192
        assert int((mask == 0).sum()) == 64

    def test_all_zero_mask_yields_zero_target(self, make_dataset_tree):
        tree = make_dataset_tree(train_pairs=["a"], mask_kind="all_bg")
        ds = SkinSegmentationDataset(
            data_dir=str(tree.data_dir), datasets=tree.config, train=True
        )
        _, mask = ds[0]
        assert mask.sum() == 0

    def test_index_zero_through_len(self, simple_tree):
        """No off-by-one — every valid index must return a pair."""
        ds = SkinSegmentationDataset(
            data_dir=str(simple_tree.data_dir), datasets=simple_tree.config, train=True
        )
        for i in range(len(ds)):
            image, mask = ds[i]
            assert image.shape[:2] == mask.shape

    def test_transform_is_applied_to_both_image_and_mask(self, simple_tree):
        """Verify the transform pipeline receives image and mask together
        (Albumentations contract). We use a stub transform that records the call."""
        calls = []

        def stub_transform(*, image, mask):
            calls.append((image.shape, mask.shape))
            # Return shape-preserving outputs so __getitem__ unpacks fine.
            return {"image": image, "mask": mask}

        ds = SkinSegmentationDataset(
            data_dir=str(simple_tree.data_dir),
            datasets=simple_tree.config,
            transform=stub_transform,
            train=True,
        )
        ds[0]
        assert len(calls) == 1
        img_shape, mask_shape = calls[0]
        assert img_shape[-1] == 3       # RGB
        assert mask_shape == img_shape[:2]   # same H, W


# ---------- log output ----------

class TestConstructionLog:
    def test_logs_paired_and_dropped_counts(self, make_dataset_tree, capsys):
        tree = make_dataset_tree(
            train_pairs=["a", "b"],
            train_orphan_images=["c", "d", "e"],  # 3 dropped
            dataset_name="testset",
        )
        SkinSegmentationDataset(
            data_dir=str(tree.data_dir), datasets=tree.config, train=True
        )
        captured = capsys.readouterr().out
        assert "testset" in captured
        assert "[train]" in captured
        assert "2 / 5" in captured
        assert "dropped 3" in captured
