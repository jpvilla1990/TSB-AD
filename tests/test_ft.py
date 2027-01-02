"""Checkpoint-free tests for FT hidden-state pooling and RAFA wiring."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from TSB_AD.models.FT import FT  # noqa: E402
from TSB_AD.models.RAFA import RAFA  # noqa: E402

rafa_module = importlib.import_module("TSB_AD.models.RAFA")
model_wrapper = importlib.import_module("TSB_AD.model_wrapper")


class _FakeAnlu:
    """Return a known (B, T, C=1, D=4) local hidden tensor."""

    def encode_query(self, win1, win1_mask, memory):
        scales = torch.arange(1, 5, dtype=win1.dtype, device=win1.device)
        local = win1.unsqueeze(-1) * scales
        return local, local, None


def _fake_ft(pool, channels):
    ft = FT.__new__(FT)
    ft.model_name = "anlu"
    ft.layer = "local"
    ft.pool = pool
    ft.device = torch.device("cpu")
    ft.batch_size = 2
    ft.model = _FakeAnlu()
    ft._channels = [
        {"mu": 0.0, "eta": 1.0, "memory": None}
        for _ in range(channels)
    ]
    return ft


def _expected_local_embeddings(Z, pool):
    scales = np.arange(1, 5, dtype=np.float32)
    parts = []
    for channel in range(Z.shape[2]):
        hidden = Z[:, :, channel, None] * scales
        if pool == "mean":
            parts.append(hidden.mean(axis=1))
        else:
            parts.append(hidden.reshape(Z.shape[0], -1))
    return np.concatenate(parts, axis=1)


def _windows():
    return np.asarray(
        [
            [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]],
            [[4.0, 40.0], [5.0, 50.0], [6.0, 60.0]],
        ],
        dtype=np.float32,
    )


def test_mean_pooling_preserves_existing_values():
    Z = _windows()
    actual = _fake_ft("mean", channels=2).embed(Z)
    expected = _expected_local_embeddings(Z, "mean")
    assert actual.shape == (2, 8)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


def test_flatten_pooling_preserves_all_hidden_values():
    Z = _windows()
    actual = _fake_ft("flatten", channels=2).embed(Z)
    expected = _expected_local_embeddings(Z, "flatten")
    assert actual.shape == (2, 2 * 3 * 4)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


def test_ft_rejects_unknown_pool_without_loading_checkpoint():
    with pytest.raises(ValueError, match="pool='unknown'"):
        FT("anlu", pool="unknown")


def test_rafa_rejects_unknown_embedding_pool():
    with pytest.raises(ValueError, match="embedding_pool='unknown'"):
        RAFA(embedding_pool="unknown")


def test_rafa_passes_embedding_pool_to_ft(monkeypatch):
    captured = {}

    class FakeFT:
        VALID_POOLS = FT.VALID_POOLS

        def __init__(self, model_name, X, pool="mean"):
            captured["model_name"] = model_name
            captured["pool"] = pool

    monkeypatch.setattr(rafa_module, "FT", FakeFT)
    monkeypatch.setattr(
        RAFA, "fit_chunk", lambda self, X: np.zeros(X.shape[0])
    )
    detector = RAFA(embeddings=True, embedding_pool="flatten")
    detector.fit(np.arange(16, dtype=float))
    assert captured == {"model_name": "anlu", "pool": "flatten"}


def test_all_rafa_wrappers_pass_embedding_pool(monkeypatch):
    calls = []

    class FakeRAFA:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.decision_scores_ = None

        def fit(self, data):
            self.decision_scores_ = np.zeros(len(data))
            return self

        def close(self):
            pass

    monkeypatch.setattr(rafa_module, "RAFA", FakeRAFA)
    wrapper_names = (
        "run_RAFA_density_only",
        "run_RAFA_distance_in_radius_only",
        "run_RAFA_all",
        "run_RAFA_knn_only",
        "run_RAFA_dd",
    )
    for name in wrapper_names:
        scores = getattr(model_wrapper, name)(
            np.arange(8, dtype=float),
            embeddings=True,
            embedding_pool="flatten",
        )
        assert scores.shape == (8,)
    assert len(calls) == len(wrapper_names)
    assert all(call["embedding_pool"] == "flatten" for call in calls)
