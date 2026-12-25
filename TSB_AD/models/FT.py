"""FT — foundation-model manager for RAFA's embedding mode.

When RAFA's ``embeddings`` boolean is True, RAFA instantiates an
:class:`FT` object and hands it the selected foundation model name.
``FT`` owns the foundation-model lifecycle that used to (or would)
live in RAFA:

* validation of the model name against :attr:`FT.VALID_MODELS`
  (unknown names raise ``ValueError`` at construction time), and
* loading of the selected foundation model as an object attribute
  (``self.model``) via :meth:`FT.load`.

This keeps the detector logic in RAFA while the embedding backend
lives in one place, and makes it easy to add more foundation models
without touching RAFA.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .Time_RCD import Time_RCD
from .base import BaseDetector


class FT:
    """Manage the foundation model(s) used for window embedding.

    Parameters
    ----------
    model_name : str
        Name of the foundation model to manage (default ``"times_rcd"``).
        Validated against :attr:`VALID_MODELS`; any other name raises
        ``ValueError`` at construction time.
    device : str or int, optional
        Device passed through to the underlying model (default: CUDA if
        available, else CPU).
    batch_size : int
        Batch size passed through to the underlying model (default 64).
    checkpoint : str, optional
        Explicit path to the model checkpoint; if omitted the model's
        Hugging Face hub defaults are used.
    cache_dir : str, optional
        Hugging Face cache directory for checkpoint downloads.
    load : bool
        If True (default), the selected foundation model is loaded
        immediately (``self.model`` is set). If False, only the name
        is validated and :meth:`load` must be called before use.
    """

    # Foundation models supported as RAFA embedding backends. To add a
    # model, append its name here and implement its loader in
    # ``_load_selected()``.
    VALID_MODELS = ("times_rcd",)

    def __init__(self, model_name="times_rcd", device=None, batch_size=64,
                 checkpoint=None, cache_dir=None, load=True):
        name = str(model_name).lower()
        if name not in self.VALID_MODELS:
            raise ValueError(
                f"model_name={model_name!r} is not a valid foundation "
                f"model. Valid models: {', '.join(self.VALID_MODELS)}")
        self.model_name = name
        self.device = device
        self.batch_size = int(batch_size)
        self.checkpoint = checkpoint
        self.cache_dir = cache_dir
        self.model: BaseDetector | None = None
        if load:
            self.load()

    def load(self) -> "FT":
        """Load the selected foundation model into ``self.model`` (idempotent)."""
        if self.model is None:
            self.model = self._load_selected()
        return self

    def _load_selected(self) -> BaseDetector:
        if self.model_name == "times_rcd":
            return self._load_times_rcd()
        # Unreachable after __init__ validation; kept as a defensive guard.
        raise ValueError(
            f"No loader for foundation model {self.model_name!r}. "
            f"Valid models: {', '.join(self.VALID_MODELS)}")

    def _load_times_rcd(self) -> BaseDetector:
        """Load the Time-RCD pretrain model as the FT model object."""
        return Time_RCD(
            batch_size=self.batch_size,
            device=self.device,
            checkpoint=self.checkpoint,
            cache_dir=self.cache_dir,
        )

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of a single window embedding from :meth:`embed`.

        Time-RCD: ``d_proj // 2`` (the hidden layer directly before the
        anomaly output), currently 128 for the default config.
        """
        model = self._require_loaded()
        if self.model_name == "times_rcd":
            return int(model.config.ts_config.d_proj) // 2
        raise AttributeError(f"{self.model_name!r} does not expose embedding_dim")

    def embed(self, X, window_size=None, normalize=True, layer="local"):
        """Embed a batch of windows into one dense vector per window.

        Runs each window through the full transformer encoder (so every
        timestep contributes) and reads the hidden layer that sits directly
        before the anomaly output: the GELU-applied output of the first
        anomaly-head linear (``anomaly_head[0]``, Linear d_proj -> d_proj // 2)
        + ``anomaly_head[1]``. This is the deepest layer with no parallel
        branches (i.e. before the 2-way anomaly split and before the separate
        reconstruction head), so it carries all window information while
        staying on a single path. Pooled over time and features into one
        dense vector per window.

        Implemented here (rather than on the foundation-model class) so the
        upstream model files stay untouched; only the public ``model``
        attributes of the loaded detector are used.

        Parameters
        ----------
        X : array-like or torch.Tensor
            Batch of windows with shape (B, window, F), or a single window of
            shape (window, F).
        window_size : int, optional
            Expected window length. If given and a window is shorter it is
            padded with zeros (masked); if longer it is truncated. If omitted
            each window is used at its own length.
        normalize : bool
            If True (default), each window is z-scored per feature before the
            forward pass (matching the ``decision_function`` path).

        Returns
        -------
        torch.Tensor
            Embeddings of shape (B, embedding_dim), one dense vector per window.
        """
        EPS = 1e-8
        model = self._require_loaded()
        nn_model = model.model  # TimeSeriesPretrainModel (nn.Module)

        data = X
        if isinstance(data, np.ndarray) or not hasattr(data, "shape"):
            data = np.asarray(data, dtype=np.float32)
        if data.ndim == 2:
            data = data[None, ...]
        if data.ndim != 3:
            raise ValueError(
                "FT.embed expects input with shape (B, window, F) or (window, F).")

        batch_size, seq_len, num_features = data.shape
        if num_features != model.input_c:
            raise ValueError(f"Expected {model.input_c} input features, got {num_features}.")
        if window_size is None:
            window_size = seq_len
        window_size = int(window_size)
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")

        if isinstance(data, torch.Tensor):
            tensor = data.detach().to(torch.float32)
        else:
            tensor = torch.from_numpy(data).to(torch.float32)
        tensor = tensor.to(model.device)

        # Pad / truncate all windows to a uniform length so they can be batched.
        pad_len = max(0, window_size - seq_len)
        if pad_len:
            tensor = F.pad(tensor, (0, 0, 0, pad_len), value=0.0)
        tensor = tensor[:, :window_size, :]

        # Mask marks the valid (non-padded) timesteps of the common window.
        mask = torch.ones(batch_size, window_size, dtype=torch.bool, device=tensor.device)
        if pad_len:
            mask[:, seq_len:] = False

        if normalize:
            valid = mask.unsqueeze(-1).to(tensor.dtype)
            denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean = (tensor * valid).sum(dim=1, keepdim=True) / denom
            var = ((tensor - mean) ** 2 * valid).sum(dim=1, keepdim=True) / denom
            std = var.sqrt().clamp_min(EPS)
            tensor = (tensor - mean) / std
            tensor = tensor.masked_fill(~mask.unsqueeze(-1), 0.0)

        nn_model.eval()
        with torch.inference_mode():
            # Full window -> per-timestep embedding (B, window, F, d_proj).
            local_embeddings = nn_model(time_series=tensor, mask=mask)
            if layer == "local":
                # 256-d encoder output (local_embeddings, d_proj, before the
                # anomaly head): (B, window, F, d_proj).
                chosen = local_embeddings
            elif layer == "anomaly":
                # Hidden layer directly before the anomaly output (single
                # path, no parallel branches): Linear(d_proj, d_proj // 2) + GELU.
                chosen = nn_model.anomaly_head[1](nn_model.anomaly_head[0](local_embeddings))
            else:
                raise ValueError(
                    f"Unknown layer {layer!r}; expected 'local' or 'anomaly'")
            # Pool over the (time, feature) dims -> one dense vector per window.
            emb = chosen.mean(dim=(1, 2))

        return emb

    def _require_loaded(self) -> BaseDetector:
        if self.model is None:
            self.load()
        return self.model

    @property
    def is_loaded(self) -> bool:
        """True once the selected foundation model object is loaded."""
        return self.model is not None

    def __repr__(self) -> str:
        state = "loaded" if self.is_loaded else "not loaded"
        return f"FT(model_name={self.model_name!r}, {state})"