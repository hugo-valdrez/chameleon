"""Tests for unet/train.py — checkpoint regex parser and seed_everything."""

from __future__ import annotations

import random
import re

import numpy as np
import pytest
import torch

import train as train_module


# ---------- checkpoint filename parsing ----------

# The regex pattern in train.py is built inline from MODEL_NAME; this fixture
# rebuilds it exactly so tests don't depend on the runtime MODEL_NAME value.
@pytest.fixture
def epoch_re():
    def _build(model_name: str = "model_checkpoint") -> re.Pattern:
        return re.compile(rf'^{re.escape(model_name)}_E(\d+)\.pth\.tar$')
    return _build


class TestEpochParser:
    @pytest.mark.parametrize(
        "filename, expected_epoch",
        [
            ("model_checkpoint_E1.pth.tar", 1),
            ("model_checkpoint_E10.pth.tar", 10),
            ("model_checkpoint_E999.pth.tar", 999),
            ("model_checkpoint_E0.pth.tar", 0),
        ],
    )
    def test_matches_valid_filenames(self, epoch_re, filename, expected_epoch):
        m = epoch_re().match(filename)
        assert m is not None
        assert int(m.group(1)) == expected_epoch

    @pytest.mark.parametrize(
        "filename",
        [
            ".DS_Store",
            "random.pth.tar",
            "model_checkpoint_Ebad.pth.tar",       # non-numeric epoch
            "model_checkpoint_E1.pth.tar.bak",     # trailing extension
            "prefix_model_checkpoint_E1.pth.tar",  # not anchored at start
            "model_checkpoint_E.pth.tar",          # missing digits
            "model_checkpoint_5.pth.tar",          # missing E
            "model_checkpoint_E1.pth",             # wrong suffix
        ],
    )
    def test_rejects_non_matching_filenames(self, epoch_re, filename):
        assert epoch_re().match(filename) is None

    def test_anchored_to_model_name_prefix(self, epoch_re):
        """A different MODEL_NAME (with underscore!) is the regression case for
        the old split('_')[2] parser, which silently misparsed it."""
        re_v2 = epoch_re("checkpoint_v2")
        # The new naming should parse cleanly.
        m = re_v2.match("checkpoint_v2_E5.pth.tar")
        assert m is not None and int(m.group(1)) == 5
        # And the OLD naming shouldn't be accepted under the new prefix.
        assert re_v2.match("model_checkpoint_E5.pth.tar") is None

    def test_max_over_unsorted_names_picks_highest_epoch(self, epoch_re):
        """Regression for the lexicographic-sort bug — E10 must be selected over E2."""
        regex = epoch_re()
        names = ["model_checkpoint_E2.pth.tar", "model_checkpoint_E10.pth.tar",
                 "model_checkpoint_E1.pth.tar"]
        parsed = {n: int(m.group(1)) for n in names if (m := regex.match(n))}
        assert max(parsed.values()) == 10  # not 2 (which lex sort would give)


# ---------- seed_everything reproducibility ----------

class TestSeedEverything:
    def test_same_seed_yields_same_random_samples(self):
        train_module.seed_everything(123)
        a_py = [random.random() for _ in range(5)]
        a_np = np.random.rand(5).tolist()
        a_t = torch.rand(5).tolist()

        train_module.seed_everything(123)
        b_py = [random.random() for _ in range(5)]
        b_np = np.random.rand(5).tolist()
        b_t = torch.rand(5).tolist()

        assert a_py == b_py
        assert a_np == b_np
        assert a_t == b_t

    def test_different_seeds_yield_different_samples(self):
        train_module.seed_everything(1)
        a = torch.rand(5).tolist()
        train_module.seed_everything(2)
        b = torch.rand(5).tolist()
        assert a != b

    def test_seeds_all_three_rngs(self):
        """A common bug: forget one of {python random, numpy, torch}. Test all three."""
        train_module.seed_everything(7)
        py1, np1, t1 = random.random(), np.random.rand(), torch.rand(1).item()

        # Burn each RNG to ensure they're independent state-wise.
        for _ in range(100):
            random.random()
            np.random.rand()
            torch.rand(1)

        train_module.seed_everything(7)
        py2, np2, t2 = random.random(), np.random.rand(), torch.rand(1).item()

        assert (py1, np1, t1) == (py2, np2, t2)
