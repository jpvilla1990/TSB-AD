"""Chroma-backed vector database for raw time-series windows.

Provides index-based ID ingestion and batched kNN queries returning only
neighbour IDs and squared L2 distances.  Distances are squared L2 as
returned by Chroma's ``hnsw:space="l2"`` — convert at the call site:
``rms = sqrt(max(d2, 0) / W)``.

When an ``embedding_fn`` is configured, it is applied to every window
matrix at BOTH ingest and query time, so both sides live in the same
embedded vector space and all distances are measured there; otherwise
raw window vectors are stored and queried as-is.
"""

from __future__ import annotations

import time

import numpy as np
import chromadb
from chromadb.config import Settings


class VectorDB:
    """Chroma-based vector store for raw time-series windows.

    Parameters
    ----------
    path : str, optional
        Persistence directory for the Chroma client.
    """

    def __init__(self, path: str | None = None,
                 embedding_fn: "callable | None" = None):
        """
        Parameters
        ----------
        path : str, optional
            Persistence directory for the Chroma client.
        embedding_fn : callable, optional
            If provided, applied to every window matrix (ingest AND query)
            before storage / retrieval, mapping (M, dim) raw windows ->
            (M, E) embeddings. Ingest and query MUST share the same
            function so both sides live in the same vector space;
            distances are then measured in embedding space.
        """
        db_path = path or "./vectorDatabase"
        self._client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = None
        self._embedding_fn = embedding_fn

    # ------------------------------------------------------------------ #
    def _embed(self, Z: np.ndarray) -> np.ndarray:
        """Apply the configured embedding function (or identity)."""
        if self._embedding_fn is None:
            return Z
        out = self._embedding_fn(Z)
        return np.ascontiguousarray(np.asarray(out, dtype=np.float32))

    # ------------------------------------------------------------------ #
    def close(self):
        """Release the Chroma client and stop its system."""
        try:
            self._client.close()
        except Exception:
            pass
        self._collection = None

    # ------------------------------------------------------------------ #
    def set_collection(self, name: str = "rafa", search_ef: int = 4096):
        """Create (or open) the HNSW collection with explicit build params.

        Parameters
        ----------
        name : str
            Collection name.
        search_ef : int
            HNSW search-time beam width.  Should be >= 2 * k_fetch for
            reliable recall.
        """
        self._collection = self._client.get_or_create_collection(
            name=name,
            metadata={
                "hnsw:space": "l2",
                "hnsw:construction_ef": 200,
                "hnsw:M": 64,
                "hnsw:search_ef": search_ef,
            },
        )

    # ------------------------------------------------------------------ #
    def count(self) -> int:
        """Return the number of documents currently in the collection."""
        if self._collection is None:
            return 0
        return int(self._collection.count())

    # ------------------------------------------------------------------ #
    def ingest(self, Z: np.ndarray, ids: list[str] | None = None,
               batch_size: int | None = None):
        """Add raw windows to the collection.

        Parameters
        ----------
        Z : (M, W) float array
            Raw window vectors (no transform applied).
        ids : list of str, optional
            One ID per row. Defaults to ``str(i)`` (= the row index) when
            omitted; callers should pass globally unique IDs (e.g. the
            window's global start position) when the collection can hold
            more than one chunk.
        batch_size : int, optional
            Rows per Chroma ``add`` call. Defaults to a dimension-aware
            value (~2M elements per batch, capped at 2000 rows) so
            high-dimensional windows cannot create huge transient batches.

        Notes
        -----
        If an ``embedding_fn`` was configured on this DB, it is applied to
        every window matrix first, so the STORED vectors are the embeddings
        (and all distances are measured in embedding space).

        Every row is jittered with tiny zero-mean noise (std 1e-5).  This
        jitter is to give stability to the Chroma HNSW index: exact
        duplicates and repetitive patterns can make searches fail, and the
        noise breaks those ties without measurably affecting kNN results.

        Embeddings are passed to Chroma as numpy arrays (not ``.tolist()``)
        so a batch never materializes as Python float objects (~32 bytes
        per element); this keeps peak memory proportional to the numpy
        array itself and avoids allocator high-water-mark growth.
        """
        Z = np.atleast_2d(np.asarray(Z))
        M = Z.shape[0]
        if ids is None:
            ids = [str(i) for i in range(M)]
        elif len(ids) != M:
            raise ValueError(f"ids length {len(ids)} != number of rows {M}")
        if batch_size is None:
            if M:
                sample = np.ascontiguousarray(Z[:1], dtype=np.float32)
                dim = self._embed(sample).shape[1]
            else:
                dim = Z.shape[1]
            batch_size = max(1, min(2000, 2_000_000 // max(1, dim)))
        rng = np.random.default_rng(0)
        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            batch = np.ascontiguousarray(Z[s:e], dtype=np.float32)
            batch = self._embed(batch)
            batch = batch + rng.normal(
                0.0, 1e-5, size=batch.shape).astype(np.float32)
            self._collection.add(
                ids=ids[s:e],
                embeddings=batch,
            )

    # ------------------------------------------------------------------ #
    def query_batch(self, Z: np.ndarray, k_fetch: int,
                    batch_size: int | None = None,
                    max_retries: int = 5,
                    retry_sleep: float = 0.05):
        """Return neighbour int64 IDs and squared-L2 distances.

        Parameters
        ----------
        Z : (M, W) float array
            Raw query vectors (same units as ingest; embedded the same way
            when an ``embedding_fn`` is configured).
        k_fetch : int
            Number of neighbours to retrieve.
        batch_size : int, optional
            Rows per Chroma query call. Defaults to a dimension-aware
            value (~2M elements per batch, capped at 512 rows).

        Returns
        -------
        ids   : (M, k_fetch) int64 array  (−1 = missing)
        dists : (M, k_fetch) float array  (squared L2; NaN = missing)

        Notes
        -----
        Query embeddings are passed as float32 numpy arrays (not
        ``.tolist()``); Chroma converts to float32 for HNSW either way, so
        results are identical while peak memory stays proportional to the
        numpy batch instead of Python float objects.
        """
        Z = np.atleast_2d(np.asarray(Z))
        M = Z.shape[0]
        if batch_size is None:
            if M:
                sample = np.ascontiguousarray(Z[:1], dtype=np.float64)
                dim = self._embed(sample).shape[1]
            else:
                dim = Z.shape[1]
            batch_size = max(1, min(512, 2_000_000 // max(1, dim)))
        count = int(self._collection.count())
        if count == 0:
            # Chroma raises on querying an empty collection; return the
            # documented "missing" shape instead.
            return (np.full((M, 1), -1, dtype=np.int64),
                    np.full((M, 1), np.nan, dtype=np.float64))
        k_fetch = max(1, min(k_fetch, count))

        ids_arr = np.full((M, k_fetch), -1, dtype=np.int64)
        dists_arr = np.full((M, k_fetch), np.nan, dtype=np.float64)

        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            batch = np.ascontiguousarray(Z[s:e], dtype=np.float64)
            batch = self._embed(batch)
            # Chroma builds/refreshes its HNSW index in the background; a query
            # racing the build can raise RuntimeError (e.g. on fragmented
            # graphs). Retry the same Chroma query with backoff; if it still
            # fails, fail loudly with enough context to diagnose.
            result = None
            last_exc = None
            for attempt in range(max_retries):
                try:
                    result = self._collection.query(
                        n_results=k_fetch,
                        query_embeddings=np.ascontiguousarray(
                            batch, dtype=np.float32),
                        include=["distances"],
                    )
                    break
                except RuntimeError as exc:
                    last_exc = exc
                    if attempt < max_retries - 1:
                        time.sleep(retry_sleep * (attempt + 1))
            if result is None:
                raise RuntimeError(
                    f"Chroma HNSW query failed after {max_retries} attempts "
                    f"(batch rows {s}:{e} of {M}, collection size {count}, "
                    f"k_fetch={k_fetch}): {last_exc!r}. "
                    "This usually means the HNSW index is still being built "
                    "or was left fragmented in the persistence directory; "
                    "re-run the series or wipe the temp DB dir."
                ) from last_exc
            for r in range(e - s):
                row = s + r
                n_ids = result["ids"][r]
                n_dists = result["distances"][r]
                n = len(n_ids) if n_ids is not None else 0
                if n > 0:
                    ids_arr[row, :n] = np.asarray(n_ids).astype(np.int64)
                    dists_arr[row, :n] = np.asarray(n_dists, dtype=np.float64)
        return ids_arr, dists_arr
