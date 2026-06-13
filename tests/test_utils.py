"""Tests for unet/utils.py — get_loaders DataLoader plumbing."""

from __future__ import annotations

from utils import get_loaders


class TestGetLoaders:
    def test_returns_separate_train_and_val_loaders(self, simple_tree):
        train_loader, val_loader = get_loaders(
            data_dir=str(simple_tree.data_dir),
            datasets=simple_tree.config,
            batch_size=2,
            train_transform=None,
            val_transform=None,
            num_workers=0,
        )
        assert train_loader is not val_loader
        assert len(train_loader.dataset) == 3
        assert len(val_loader.dataset) == 1

    def test_train_loader_shuffles_val_does_not(self, simple_tree):
        train_loader, val_loader = get_loaders(
            data_dir=str(simple_tree.data_dir),
            datasets=simple_tree.config,
            batch_size=2,
            train_transform=None,
            val_transform=None,
            num_workers=0,
        )
        # PyTorch wraps the sampler — train should be a random sampler, val sequential.
        from torch.utils.data import RandomSampler, SequentialSampler
        assert isinstance(train_loader.sampler, RandomSampler)
        assert isinstance(val_loader.sampler, SequentialSampler)

    def test_persistent_workers_off_when_num_workers_zero(self, simple_tree):
        """PyTorch raises if persistent_workers=True with num_workers=0;
        get_loaders must guard against that."""
        train_loader, val_loader = get_loaders(
            data_dir=str(simple_tree.data_dir),
            datasets=simple_tree.config,
            batch_size=2,
            train_transform=None,
            val_transform=None,
            num_workers=0,
        )
        assert train_loader.persistent_workers is False
        assert val_loader.persistent_workers is False

    def test_persistent_workers_on_when_num_workers_positive(self, simple_tree):
        train_loader, val_loader = get_loaders(
            data_dir=str(simple_tree.data_dir),
            datasets=simple_tree.config,
            batch_size=2,
            train_transform=None,
            val_transform=None,
            num_workers=2,
        )
        assert train_loader.persistent_workers is True
        assert val_loader.persistent_workers is True

    def test_pin_memory_passes_through(self, simple_tree):
        train_loader, val_loader = get_loaders(
            data_dir=str(simple_tree.data_dir),
            datasets=simple_tree.config,
            batch_size=2,
            train_transform=None,
            val_transform=None,
            num_workers=0,
            pin_memory=True,
        )
        assert train_loader.pin_memory is True
        assert val_loader.pin_memory is True

    def test_pin_memory_defaults_to_false(self, simple_tree):
        train_loader, _ = get_loaders(
            data_dir=str(simple_tree.data_dir),
            datasets=simple_tree.config,
            batch_size=2,
            train_transform=None,
            val_transform=None,
            num_workers=0,
        )
        assert train_loader.pin_memory is False

    def test_batch_size_threads_through(self, simple_tree):
        train_loader, _ = get_loaders(
            data_dir=str(simple_tree.data_dir),
            datasets=simple_tree.config,
            batch_size=7,
            train_transform=None,
            val_transform=None,
            num_workers=0,
        )
        assert train_loader.batch_size == 7
