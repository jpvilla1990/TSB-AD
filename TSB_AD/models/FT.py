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
        from .Time_RCD import Time_RCD  # deferred: torch + HF download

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

    def embed(self, X, window_size=None, normalize=True):
        """Embed a batch of windows into one dense vector per window.

        Delegates to the loaded foundation model's ``embed``.

        Parameters
        ----------
        X : array-like or torch.Tensor
            Batch of windows with shape (B, window, F), or a single window of
            shape (window, F).
        window_size : int, optional
            Expected window length (shorter windows padded, longer truncated).
        normalize : bool
            Per-feature z-score each window before the forward pass.

        Returns
        -------
        torch.Tensor
            Embeddings of shape (B, embedding_dim), one vector per window.
        """
        model = self._require_loaded()
        embed_fn = getattr(model, "embed", None)
        if embed_fn is None:
            raise AttributeError(
                f"Foundation model {self.model_name!r} does not implement embed().")
        return embed_fn(X, window_size=window_size, normalize=normalize)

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