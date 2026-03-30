"""Tests for koelab runner."""

import pytest

from koelab.runner import _get_engine_class


def test_get_seed_vc_engine():
    cls = _get_engine_class("seed_vc")
    from koelab.engines.seed_vc import SeedVCEngine

    assert cls is SeedVCEngine


def test_get_unknown_engine():
    with pytest.raises(ValueError, match="Unknown engine"):
        _get_engine_class("nonexistent_engine")
